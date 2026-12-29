# Semidefinite Programming: Interior-Point Solver with Max-Cut, Lovász Theta and Sum-of-Squares

## Overview

Semidefinite programming (SDP) optimises a linear function over symmetric positive
semidefinite matrices. It gives some of the strongest tractable relaxations known for
combinatorial and polynomial problems. This project implements an SDP solver with NumPy
and uses it for three classic applications:

| Module | Contents |
|--------|----------|
| `conic_relax/solver.py` | Primal-dual interior-point method for block SDP/LP cones |
| `conic_relax/maxcut.py` | Goemans-Williamson relaxation and rounding, triangle cutting planes, exact baseline |
| `conic_relax/mixing.py` | Low-rank Burer-Monteiro (mixing method) solver with a dual certificate |
| `conic_relax/theta.py` | Lovász theta, Schrijver's theta', exact maximum independent set |
| `conic_relax/sos.py` | Sum-of-squares certificates and Lasserre relaxations with constraints |
| `conic_relax/graphs.py` | Graph families and the strong product |

## How it works

**Interior point.** The solver handles `min <C,X>` subject to `<A_i,X> = b_i`, `X ⪰ 0`
together with its dual `max bᵀy`, `Z = C − Σ yᵢAᵢ ⪰ 0`. It follows the central path
`XZ = μI` using the HKM search direction. Each iteration forms the Schur complement
`M_ij = tr(A_i X A_j Z⁻¹)`, takes an affine predictor step, chooses the centring
parameter from the predicted reduction in `μ`, and applies Mehrotra's corrector. Step
lengths come from the smallest eigenvalue of `L⁻¹ ΔX L⁻ᵀ`, where `X = LLᵀ`. No feasible
starting point is needed.

**Max-Cut.** Relaxing `x_i ∈ {±1}` to unit vectors gives `max ¼<L,X>` with `diag(X) = 1`.
Rounding with a random hyperplane achieves at least 0.87856 of the optimum in expectation
for non-negative weights. Violated triangle inequalities are then added as cutting planes.
Every reported upper bound is recomputed from the dual multipliers with an eigenvalue
shift, so it remains valid up to floating-point error even if the solver stops early.

**Mixing method.** Each vector is updated in closed form, `v_i ← −g_i/‖g_i‖` with
`g_i = Σ_j w_ij v_j`, using rank about `√(2n)`.

**Theta.** `θ(G) = max <J,X>` with `tr X = 1` and `X_ij = 0` on edges satisfies
`α(G) ≤ θ(G) ≤ χ(Ḡ)`. Schrijver's variant adds `X ≥ 0`.

**Sum of squares.** To bound `min p(x)` on `{g_k ≥ 0}`, find the largest `γ` with
`p − γ = σ₀ + Σ σ_k g_k`, where each `σ` has the form `mᵀQm` with `Q ⪰ 0`. The dual
variables are pseudo-moments. When the minimiser is unique and the relaxation is exact,
the first-order moments recover it.

## Complexity

For `m` constraints and a matrix block of order `n`:

| Routine | Time per iteration | Memory |
|---------|--------------------|--------|
| Interior point | `O(m n³ + m² n² + m³)` | `O(m n² + m²)` |
| Mixing method (one sweep, dense weights) | `O(n² k)`, `k ≈ √(2n)` | `O(n² + nk)` |
| Hyperplane rounding (per sample) | `O(n²)` | `O(n²)` |
| Triangle separation | `O(n³)` | `O(number of violations)` |
| Exact Max-Cut / independent set | exponential | — |

Interior-point methods typically need a few dozen iterations. The sum-of-squares basis
has `C(v+d, d)` monomials for `v` variables and order `d`, which limits it to small
problems.

## Usage

```python
from conic_relax import (cycle_graph, goemans_williamson, lovasz_theta,
                         minimize_polynomial, petersen_graph)

cut = goemans_williamson(petersen_graph(), rounds=200, seed=0)
print(cut.value, cut.upper_bound)          # 12.0  12.5

print(lovasz_theta(cycle_graph(5)).value)  # 2.23606...

# min x^4 - 3x^2 + x
res = minimize_polynomial({(4,): 1.0, (2,): -3.0, (1,): 1.0}, nvars=1)
print(res.lower_bound, res.minimizer)
```

A general problem is described by cone blocks:

```python
import numpy as np
from conic_relax import Block, SDPProblem, solve_sdp

C = np.array([[2.0, 1.0], [1.0, 3.0]])
res = solve_sdp(SDPProblem([Block(C, np.eye(2)[None])], [1.0]))  # smallest eigenvalue
```

Run the tests and demo with `python -m pytest -q` and `python examples/demo.py`.

## Results

From `examples/demo.py` (Python 3.12, two cores; timings vary by machine).

**Max-Cut** (200 hyperplanes; the last column is the bound after at most five rounds of cuts)

| Graph | Optimum | SDP bound | Best rounded | Mean rounded / opt | With triangles |
|-------|--------:|----------:|-------------:|-------------------:|---------------:|
| C5 | 4 | 4.523 | 4 | 1.000 | 4.000 |
| Petersen | 12 | 12.500 | 12 | 0.916 | 12.000 |
| G(16, 0.5), weighted | 207 | 213.394 | 207 | 0.956 | 207.000 |
| G(18, 0.4) | 46 | 47.169 | 46 | 0.954 | 46.000 |
| Paley 17 | 44 | 44.887 | 44 | 0.929 | 44.887 |

Triangle inequalities close the gap on four of the five graphs. They do not improve the
bound on the highly symmetric Paley graph.

**Scaling** on `G(n, 8/n)`

| n | Interior-point bound | time (s) | Mixing objective | Certified bound | time (s) |
|--:|---------------------:|---------:|-----------------:|----------------:|---------:|
| 50 | 161.34 | 0.03 | 161.34 | 161.35 | 0.01 |
| 100 | 294.25 | 0.26 | 294.25 | 294.25 | 0.15 |
| 200 | 653.11 | 2.75 | 653.11 | 653.11 | 0.25 |
| 800 | — | — | 2590.63 | 2590.65 | 3.24 |

**Theta and sum of squares**

- `θ(C5 ⊠ C5) = 5 = α(C5 ⊠ C5)`, which gives Lovász's proof that the Shannon capacity of
  the pentagon is `√5`.
- The six-hump camel function is bounded exactly at −1.031628. The moment matrix has rank
  2, matching its two global minimisers, so first-order moments alone do not locate them.
- The Motzkin polynomial is non-negative but not a sum of squares (margin −0.0070).

## Limitations

- Dense linear algebra only; the interior-point method suits a few hundred rows and
  constraints.
- Infeasible or unbounded problems are reported as `failed`; no infeasibility certificate
  is produced.
- Minimiser extraction covers only the unique-minimiser case.

## References

- M. X. Goemans and D. P. Williamson, "Improved approximation algorithms for maximum cut
  and satisfiability problems using semidefinite programming", *J. ACM* 42(6), 1995.
- L. Lovász, "On the Shannon capacity of a graph", *IEEE Trans. Inform. Theory* 25(1), 1979.
- A. Schrijver, "A comparison of the Delsarte and Lovász bounds", *IEEE Trans. Inform.
  Theory* 25(4), 1979.
- C. Helmberg, F. Rendl, R. Vanderbei and H. Wolkowicz, "An interior-point method for
  semidefinite programming", *SIAM J. Optim.* 6(2), 1996.
- S. Mehrotra, "On the implementation of a primal-dual interior point method", *SIAM J.
  Optim.* 2(4), 1992.
- P.-W. Wang, W.-C. Chang and J. Z. Kolter, "The mixing method: low-rank coordinate descent
  for semidefinite programming with diagonal constraints", arXiv:1706.00476, 2017.
- J. B. Lasserre, "Global optimization with polynomials and the problem of moments",
  *SIAM J. Optim.* 11(3), 2001.
- P. A. Parrilo, "Semidefinite programming relaxations for semialgebraic problems",
  *Math. Programming* 96, 2003.
- S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004.

---

**Author:** Dr. Kainat Rizwan
