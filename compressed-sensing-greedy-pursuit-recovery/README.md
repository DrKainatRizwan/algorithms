# Compressed Sensing: Greedy Pursuit, Iterative Thresholding and Basis Pursuit

## Overview
From-scratch NumPy implementations of sparse recovery: given `y = A x` with `A` of size `m x n`, `m << n`, and `x` k-sparse, recover `x`. Included are Orthogonal Matching Pursuit, CoSaMP, Subspace Pursuit, Iterative Hard Thresholding (fixed and normalised step), basis pursuit (ADMM), LASSO (FISTA), plus coherence, restricted-isometry estimation and Donoho–Tanner phase-transition experiments.

## How it works
- **OMP**: pick the column most correlated with the residual, re-solve least squares on the support.
- **CoSaMP / Subspace Pursuit**: add 2k (or k) proxy candidates, solve least squares on the union, prune back to k.
- **IHT / NIHT**: `x <- H_k(x + mu A^T (y - A x))`; NIHT picks `mu` by line search on the support.
- **Basis pursuit**: `min ||x||_1 s.t. Ax = y`, ADMM with a pre-factorised projection onto the affine set.
- **Diagnostics**: mutual coherence vs the Welch bound, `k < (1 + 1/mu)/2` guarantee, delta_k lower estimates.

## Complexity
OMP: O(k·mn) plus k small least-squares solves. CoSaMP/SP: O(mn + m k^2) per iteration. IHT: O(mn) per iteration. Basis pursuit: O(m^2 n) set-up, O(mn) per iteration. Memory O(mn).

## Usage
```python
import numpy as np
from sparse_recovery import gaussian_matrix, random_sparse_signal, cosamp, relative_error
rng = np.random.default_rng(0)
A = gaussian_matrix(100, 256, rng); x = random_sparse_signal(256, 10, rng)
print(relative_error(cosamp(A, A @ x, 10).x, x))
```
Run `python examples/demo.py` and `python -m pytest -q`.

## Results (from the demo; m=100, n=256, k=10, noise 0.01)
| Method | Rel. error | Iterations | Time (ms) |
|---|---|---|---|
| OMP | 0.0085 | 10 | 0.8 |
| CoSaMP | 0.0084 | 4 | 6.9 |
| Subspace Pursuit | 0.0085 | 2 | 0.5 |
| IHT (1000 it.) | 0.3939 | 1000 | 30.6 |
| NIHT | 0.0085 | 500 | 22.0 |
| Basis pursuit (2000 it.) | 0.0317 | 2000 | 69.4 |

Exact-recovery rate, m=64, n=128, 10 trials:

| k | OMP | CoSaMP | SP | BP |
|---|---|---|---|---|
| 4 | 1.0 | 1.0 | 1.0 | 1.0 |
| 8 | 1.0 | 1.0 | 1.0 | 1.0 |
| 12 | 0.8 | 1.0 | 1.0 | 1.0 |
| 16 | 0.3 | 0.8 | 0.9 | 1.0 |
| 20 | 0.1 | 0.5 | 0.9 | 1.0 |

Plain IHT with the conservative step 1/||A||² converges slowly; the coherence guarantee is very pessimistic (k=1) compared with observed behaviour.

## References
- Pati, Rezaiifar, Krishnaprasad (1993), Orthogonal Matching Pursuit.
- Tropp (2004), Greed is Good.
- Needell, Tropp (2009), CoSaMP.
- Dai, Milenkovic (2009), Subspace Pursuit.
- Blumensath, Davies (2009, 2010), Iterative Hard Thresholding.
- Candès, Tao (2005), Decoding by Linear Programming.
- Donoho, Tanner (2009), Counting faces of randomly projected polytopes.
- Boyd et al. (2011), Distributed Optimization and ADMM.

---

**Author:** Dr. Kainat Rizwan
