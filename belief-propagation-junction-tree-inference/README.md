# Belief Propagation and Junction-Tree Inference on Discrete Graphical Models

## Overview

A from-scratch library for exact and approximate inference in discrete graphical models, using only NumPy. It covers:

- a small factor algebra (product, marginalisation, maximisation, conditioning, division),
- greedy elimination orderings (min-fill, min-degree) and **variable elimination** for marginals, the partition function and MAP,
- **sum-product and max-product belief propagation** on factor graphs, with damping, convergence tracking and the Bethe approximation to `log Z`,
- **junction-tree inference** (triangulation, maximal cliques, maximum-weight spanning tree, Shafer-Shenoy two-pass calibration) with evidence, MAP decoding and a running-intersection checker,
- a Gibbs sampler as a stochastic baseline,
- model generators (Ising grids, random trees, chains, random higher-order factor models, the sprinkler Bayesian network) and a brute-force oracle used throughout the tests.

## How it works

**Factors.** A model is a product `P(x) ∝ ∏_a f_a(x_a)`. Each `f_a` is a table with one axis per variable; products align axes by broadcasting.

**Variable elimination.** Variables are summed (or maximised) out one at a time: multiply all factors that mention `v`, then marginalise `v`. The cost is exponential in the induced width of the elimination order; min-fill picks the variable adding the fewest fill-in edges. MAP uses max-product and back-tracks through the stored intermediate factors.

**Belief propagation.** On the factor graph, variable-to-factor messages are the product of the other incoming messages, and factor-to-variable messages multiply the factor with incoming variable messages and sum (or max) out the other variables. On a tree, the messages converge after at most diameter sweeps and the beliefs are exact marginals. With cycles the same updates are iterated ("loopy BP"); fixed points are stationary points of the Bethe free energy, so `log Z ≈ −F_Bethe` is exposed as `log_partition_bethe()`. Damping `m ← (1−d)·m_new + d·m_old` helps convergence at stronger coupling.

**Junction tree.** Eliminating in a fixed order triangulates the interaction graph; the maximal cliques of the result are joined by a maximum-weight spanning tree (weight = separator size), which guarantees the running intersection property. Each factor is assigned to a clique that covers it, and messages are passed leaves-to-root then root-to-leaves. After calibration every clique belief is the exact (max-)marginal of its variables, and the root belief sums to `Z`. Evidence is injected via indicator factors, giving `P(evidence)` as a ratio of partition functions. Disconnected models are handled via empty separators.

## Complexity

Let `n` be the number of variables, `k` the largest cardinality and `w` the induced width of the chosen order.

| Method | Time | Space |
|---|---|---|
| Variable elimination (one query) | `O(n · k^(w+1))` | `O(k^(w+1))` |
| Junction tree (all clique marginals) | `O(n · k^(w+1))` for the full two passes | `O(n · k^(w+1))` |
| BP on a tree | `O(E · k^2)` per sweep (pairwise), converges in ≤ diameter sweeps | `O(E · k)` |
| Loopy BP | same per sweep, no guarantee on sweeps | `O(E · k)` |
| Gibbs sampling | `O(sweeps · n · k)` | `O(n · k)` |

Finding the optimal elimination order is NP-hard; the greedy heuristics give upper bounds on treewidth.

## Usage

```python
import numpy as np
from graphical_inference import (ising_grid, JunctionTree, BeliefPropagation,
                                 variable_elimination, sprinkler_network)

net = sprinkler_network()
print(variable_elimination(net, [2], evidence={3: 1}).table)   # P(Rain | WetGrass=1)

m = ising_grid(5, 5, coupling=0.3, rng=np.random.default_rng(2))
jt = JunctionTree(m)
jt.calibrate()                       # exact marginals and log Z
print(jt.log_partition(), jt.marginal([0]).table)

bp = BeliefPropagation(m, damping=0.5)
bp.run(max_iters=500)                # loopy approximation
print(bp.belief(0), bp.log_partition_bethe())

jt.calibrate(mode="max")             # exact MAP
assignment, value = jt.map_assignment()
```

Run the demo with `python examples/demo.py` and the tests with `python -m pytest -q`.

## Results

Output of `examples/demo.py` (runs in about 7 seconds).

Sprinkler network, `P(Rain | WetGrass=1)`: variable elimination and junction tree both give **0.7079** (`P(evidence) = 0.6471`).

BP on a 40-node random tree: converged in 12 sweeps, max deviation from the junction tree `2.2e-16`, Bethe `log Z` = 44.095977 = exact.

Loopy BP on a 5×5 Ising grid (field 0.3), max absolute marginal error versus the exact junction tree (`*` = undamped BP not converged within 300 sweeps):

| J | BP sweeps | BP error | damped (0.5) error | Gibbs error (1500 sweeps) | Bethe Δlog Z |
|---|---|---|---|---|---|
| 0.1 | 13 | 0.0001 | 0.0001 | 0.0213 | -0.0014 |
| 0.3 | 43 | 0.0116 | 0.0116 | 0.0307 | -0.1100 |
| 0.5 | 145 | 0.3079 | 0.3079 | 0.0484 | -0.6678 |
| 0.8 | 300* | 0.5571 | 0.4469 | 0.4096 | -15.3169 |
| 1.2 | 300* | 0.5400 | 0.4600 | 0.5401 | -57.2167 |

Loopy BP is excellent under weak coupling and degrades once the loops carry strong correlations, where Gibbs sampling also mixes slowly.

Junction-tree cost on `n × n` grids (greedy min-fill width; the true treewidth is `n`):

| Grid | Width | Max clique | Table entries | Time (s) |
|---|---|---|---|---|
| 4×4 | 4 | 5 | 224 | 0.002 |
| 6×6 | 6 | 7 | 1248 | 0.007 |
| 8×8 | 10 | 11 | 7264 | 0.015 |
| 10×10 | 13 | 14 | 41824 | 0.033 |

On a 6×6 grid, variable elimination and the junction tree agree on `log Z = 43.617962`. On a 4×4 grid, damped loopy max-product recovers the exact MAP (log-score 19.9552, Hamming distance 0).

## References

- J. Pearl, *Probabilistic Reasoning in Intelligent Systems*, Morgan Kaufmann, 1988.
- S. L. Lauritzen and D. J. Spiegelhalter, "Local computations with probabilities on graphical structures and their application to expert systems", *JRSS B* 50(2), 1988.
- G. Shafer and P. Shenoy, "Probability propagation", *Annals of Mathematics and Artificial Intelligence* 2, 1990.
- F. R. Kschischang, B. J. Frey and H.-A. Loeliger, "Factor graphs and the sum-product algorithm", *IEEE Trans. Information Theory* 47(2), 2001.
- J. S. Yedidia, W. T. Freeman and Y. Weiss, "Constructing free-energy approximations and generalized belief propagation algorithms", *IEEE Trans. Information Theory* 51(7), 2005.
- D. Koller and N. Friedman, *Probabilistic Graphical Models: Principles and Techniques*, MIT Press, 2009.

---

**Author:** Dr. Kainat Rizwan
