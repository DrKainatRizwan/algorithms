# Frank-Wolfe and Projection-Free Optimisation: Vanilla, Away-Step and Pairwise Variants

## Overview
A from-scratch numpy implementation of the Frank-Wolfe (conditional gradient) family for minimising smooth convex functions over compact convex sets that are accessed only through a *linear minimisation oracle* (LMO). No projections are needed, iterates are sparse convex combinations of atoms, and the Frank-Wolfe gap gives a free optimality certificate.

Contents of the `frank_wolfe` package:
- `domains.py` – simplex, l1 ball, l2 ball, box and nuclear-norm ball LMOs (power iteration for the top singular pair).
- `objectives.py` – quadratic, least squares, logistic loss and matrix completion, with exact or golden-section line search.
- `solvers.py` – vanilla FW, away-step FW and pairwise FW with active-set bookkeeping.
- `projections.py` – Euclidean simplex / l1 projections and projected gradient, used as a baseline.
- `diagnostics.py` – empirical rate fitting and problem generators.

## How it works
Each iteration computes `s = argmin_{s in C} <grad f(x), s>` and moves `x <- x + gamma (s - x)`. The gap `g(x) = <grad f(x), x - s>` upper-bounds `f(x) - f*`. Step sizes are either the open-loop `2/(k+2)` or a line search.

Vanilla FW converges at O(1/k) but zig-zags when the optimum lies on a low-dimensional face. **Away-step FW** may instead take weight *away* from the worst active atom; **pairwise FW** shifts mass directly from the away atom to the FW atom. On polytopes with strongly convex objectives both converge linearly (Lacoste-Julien & Jaggi, 2015). For matrix problems, the nuclear-norm LMO needs only one leading singular pair, so the iterate has rank at most k.

## Complexity
- Iteration cost: one gradient plus one LMO: O(n) for simplex / l1, O(nnz · power iterations) for the nuclear ball. Projected SVD alternatives cost a full SVD.
- Memory: O(n) for vanilla FW; active-set variants additionally store at most k atoms, O(k n).
- Rates: O(1/k) general; linear for away/pairwise on polytopes with strong convexity.

## Usage
```python
from frank_wolfe import Simplex, away_step_fw
from frank_wolfe.diagnostics import random_quadratic

f, L = random_quadratic(30, mu=0.2, seed=1)
res = away_step_fw(f, Simplex(), 30, iters=200)
print(res.gaps[-1], res.active)   # certificate and number of atoms used
```
Run `python examples/demo.py` for the full demo and `python -m pytest -q` for the 20 tests.

## Results
Suboptimality `f(x_k) - f*` for a random quadratic on the simplex (n=30, mu=0.2), from `examples/demo.py`:

| Method | k=10 | k=50 | k=200 | atoms |
|---|---|---|---|---|
| FW (open step) | 6.8e-03 | 2.6e-04 | 1.9e-06 | – |
| FW (line search) | 5.0e-03 | 1.9e-03 | 6.5e-04 | – |
| Away-step FW | 1.7e-06 | 1.1e-16 | 1.1e-16 | 5 |
| Pairwise FW | 7.9e-07 | 0 | 0 | 5 |
| Projected gradient | 8.1e-08 | 3.3e-16 | 3.3e-16 | – |

Away-step and pairwise FW reach machine precision with a 5-atom active set. On sparse regression over the l1 ball (m=100, n=60, 4 true nonzeros) the exact support is recovered with l2 error 0.0043. On low-rank matrix completion (40x30, rank 3, 40% observed, nuclear ball) the training loss falls from 0.5585 to 0.00049 with held-out RMSE 0.248 against a signal standard deviation of 1.04.

## References
- M. Frank, P. Wolfe, "An algorithm for quadratic programming", Naval Research Logistics, 1956.
- M. Jaggi, "Revisiting Frank-Wolfe: Projection-free sparse convex optimization", ICML 2013.
- S. Lacoste-Julien, M. Jaggi, "On the global linear convergence of Frank-Wolfe optimization variants", NeurIPS 2015.
- J. Guélat, P. Marcotte, "Some comments on Wolfe's away step", Mathematical Programming, 1986.
- J. Duchi et al., "Efficient projections onto the l1-ball for learning in high dimensions", ICML 2008.

---

**Author:** Dr. Kainat Rizwan
