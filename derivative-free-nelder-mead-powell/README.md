# Derivative-Free Optimisation: Nelder-Mead, Powell, Pattern Search and Model-Based Trust Regions

## Overview

Many objectives are black boxes: simulators, noisy experiments, non-smooth losses. Gradients are unavailable or unreliable, so we need methods that use only function values. This project implements four families from scratch with NumPy, behind one interface, and compares them under a fixed evaluation budget.

| Method | Module | Idea |
|---|---|---|
| Nelder-Mead (classic and dimension-adaptive) | `simplex.py` | Reflect/expand/contract/shrink a simplex of n+1 points |
| Powell's conjugate directions | `powell.py`, `linesearch.py` | Successive Brent line searches along an evolving direction set |
| Generalised pattern search (+ randomised polling) | `pattern.py` | Poll a positive spanning set on a mesh; expand on success, contract on failure |
| Model-based trust region | `model_based.py` | Regress a quadratic on nearby samples, minimise it in a ball, accept by actual/predicted ratio |

`functions.py` holds the test problems (sphere, ill-conditioned ellipsoid, Rosenbrock, Powell singular, Beale, L1 norm, noise wrapper) and `benchmark.py` runs every solver on each.

## How it works

**Nelder-Mead.** The simplex is sorted by value; the worst vertex is reflected through the centroid of the rest. Depending on the result it is expanded, contracted (inside or outside) or the whole simplex shrinks toward the best vertex. The adaptive variant (Gao & Han) uses coefficients `1, 1+2/n, 0.75-1/(2n), 1-1/n`, which avoids the collapse of the simplex in higher dimensions.

**Powell.** Each sweep minimises along each direction in turn using bracketing plus Brent's method (parabolic interpolation safeguarded by golden section). The direction of the largest decrease is replaced by the sweep's net displacement only if Powell's determinant criterion says the set stays well conditioned. On a quadratic this yields conjugate directions and finite termination.

**Pattern search.** At each iteration `x + h d` is polled for every `d` in a positive spanning set (±e_i, or the minimal n+1 set). Success moves the centre and doubles `h`; failure halves it. Convergence to a stationary point holds for smooth functions and, with these sets, works well on non-smooth ones such as the L1 norm. A randomised variant polls a fresh random orthonormal ± basis each iteration.

**Model-based trust region.** A quadratic with minimum Hessian norm is fitted by least squares to the samples within 4Δ of the incumbent. The subproblem `min g·s + ½ sᵀHs, ‖s‖ ≤ Δ` is solved exactly via an eigen-decomposition and a bisection on the multiplier, including the indefinite and hard cases. The ratio ρ = actual / predicted reduction accepts the step and grows or shrinks Δ; when too few nearby points exist, a geometry-improving sample is added instead of shrinking.

## Complexity

With n variables:

| Method | Cost per iteration | Memory |
|---|---|---|
| Nelder-Mead | 1-2 evaluations (n for shrink), O(n log n) sorting | O(n²) |
| Powell | O(n) line searches, ≈ 10-30 evaluations each | O(n²) |
| Pattern search | up to 2n evaluations | O(n) |
| Model-based TR | 1-2 evaluations plus O(m p²) least squares and O(n³) subproblem, with p=(n+1)(n+2)/2 | O(m n²) |

Evaluation counts to a fixed accuracy typically scale like O(n²) for Nelder-Mead/Powell on smooth problems, O(n) per mesh sweep for pattern search, and the model-based method is the most evaluation-efficient on smooth objectives.

## Usage

```python
import numpy as np
from derivative_free import nelder_mead, powell, pattern_search, model_trust_region
from derivative_free.functions import rosenbrock

x0 = np.array([-1.2, 1.0])
for solver in (nelder_mead, powell, pattern_search, model_trust_region):
    r = solver(rosenbrock, x0, max_evals=4000)
    print(solver.__name__, r.fun, r.nfev, r.success)
```

Every solver returns a `Result` with `x`, `fun`, `nfev`, `nit`, `success`, `message` and a best-so-far `history`.

## Results

Final objective after a 4000-evaluation budget (`python examples/demo.py`):

```
problem         nelder-mead    nm-classic        powell       pattern  rand-pattern      model-tr
sphere             2.54e-17      2.23e-17      1.58e-33      0.00e+00      6.30e-17      7.26e-24
ellipsoid          1.44e-16      1.26e-16      2.44e-32      0.00e+00      3.14e-06      3.51e-23
rosenbrock2        1.10e-18      1.10e-18      5.44e-26      2.02e-03      5.23e-07      1.22e-15
rosenbrock4        1.98e-17      1.87e-17      8.16e-25      1.92e-03      1.02e-02      3.70e+00
powell4            5.66e-29      9.87e-32      1.19e-17      9.24e-14      7.62e-06      2.55e-14
beale              6.11e-18      6.11e-18      1.66e-26      2.10e-15      1.50e-16      3.06e-15
```

Notes:
- On 4-D Rosenbrock the model-based method converges (202 evaluations) to the known local minimiser near (-1, 1, 1, 1) with f ≈ 3.70; the other methods find the global minimum.
- On the non-smooth 4-D L1 norm, classic Nelder-Mead stalls at f ≈ 1.08 while the adaptive variant reaches 4.6e-10 in 615 evaluations; pattern search reaches 8.9e-9.
- On a noisy sphere (σ = 1e-3, 1500 evaluations) the true value at the returned point is 5.7e-4 for Nelder-Mead and 7.9e-5 for the model-based method.

Run the tests with `python -m pytest -q` (24 tests).

## References

- J. A. Nelder, R. Mead, "A simplex method for function minimization", *Comput. J.* 7 (1965).
- F. Gao, L. Han, "Implementing the Nelder-Mead simplex algorithm with adaptive parameters", *Comput. Optim. Appl.* 51 (2012).
- M. J. D. Powell, "An efficient method for finding the minimum of a function of several variables without calculating derivatives", *Comput. J.* 7 (1964).
- R. P. Brent, *Algorithms for Minimization without Derivatives* (1973).
- V. Torczon, "On the convergence of pattern search algorithms", *SIAM J. Optim.* 7 (1997).
- T. Kolda, R. Lewis, V. Torczon, "Optimization by direct search: new perspectives on some classical and modern methods", *SIAM Review* 45 (2003).
- A. Conn, K. Scheinberg, L. Vicente, *Introduction to Derivative-Free Optimization* (SIAM, 2009).
- M. J. D. Powell, "The NEWUOA software for unconstrained optimization without derivatives" (2006).

---

**Author:** Dr. Kainat Rizwan
