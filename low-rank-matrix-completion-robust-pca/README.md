# Low-Rank Matrix Completion and Robust PCA

## Overview
From-scratch NumPy implementations of three families of low-rank recovery methods:

- **Matrix completion** from partial entries: Singular Value Thresholding (SVT), alternating least squares (ALS) and Soft-Impute.
- **Robust PCA** via Principal Component Pursuit (PCP), solved with an inexact augmented Lagrange multiplier method (ALM) and accelerated proximal gradient (APG).
- Utilities: proximal operators, incoherence estimation, synthetic ratings and a toy video background/foreground separation.

## How it works
Completion seeks the lowest-rank matrix agreeing with observed entries; the convex surrogate minimises the nuclear norm. SVT iterates `X = shrink(Y, tau)`, `Y += delta * P_Omega(M - X)`. Soft-Impute alternates filling missing entries with the current estimate and soft-thresholding singular values. ALS fixes the rank r and solves ridge least-squares problems for each row/column factor in turn.

PCP splits `M = L + S` by solving `min ||L||_* + lam ||S||_1 s.t. L + S = M` with `lam = 1/sqrt(max(m, n))`. The ALM alternates singular value thresholding for `L`, entrywise soft-thresholding for `S` and a dual ascent step, increasing the penalty `mu` geometrically.

## Complexity
Each SVT / Soft-Impute / PCP iteration costs one SVD, O(mn·min(m,n)), with O(mn) memory. An ALS sweep costs O((|Omega|) r^2 + (m+n) r^3) with O((m+n) r) factor memory.

## Usage
```python
import numpy as np
from low_rank_recovery import *
rng = np.random.default_rng(0)
M = low_rank_matrix(100, 100, 3, rng)
mask = random_mask(M.shape, 0.5, rng)
X = als_complete(M, mask, rank=3, reg=1e-6).X
L0 = M; out = pcp_alm(M + sparse_corruption(M.shape, 0.05, 5.0, rng))
```
Run `python examples/demo.py` for the full demo and `python -m pytest -q` for tests.

## Results (from the demo, seed 0)
Completion of a 100x100 rank-3 matrix (relative error):

| Observed | SVT | ALS | Soft-Impute (lam=0.3) |
|---|---|---|---|
| 30% | 2.0e-02 | 1.4e-06 | 9.5e-02 |
| 50% | 1.7e-05 | 1.4e-06 | 8.3e-02 |
| 70% | 1.3e-05 | 8.7e-07 | 8.5e-03 |

Synthetic ratings (200x100, 30% observed): mean-baseline test RMSE 0.891; Soft-Impute 0.225 (lam=1, rank 40), 0.232 (lam=3, rank 8), 0.337 (lam=6, rank 3).

Robust PCA on 150x150 rank-5 matrices: recovery error about 1e-7 with 2%, 5% and 10% corrupted entries (14-18 iterations, under 0.1 s); at 30% corruption PCP fails (error 0.32, rank 100), matching the theory's sparsity limit. The toy video separation recovers a rank-1 background with foreground IoU 1.0.

## References
- Cai, Candès, Shen. A Singular Value Thresholding Algorithm for Matrix Completion. SIAM J. Optim., 2010.
- Candès, Recht. Exact Matrix Completion via Convex Optimization. FoCM, 2009.
- Mazumder, Hastie, Tibshirani. Spectral Regularization Algorithms for Learning Large Incomplete Matrices. JMLR, 2010.
- Candès, Li, Ma, Wright. Robust Principal Component Analysis? JACM, 2011.
- Lin, Chen, Ma. The Augmented Lagrange Multiplier Method for Exact Recovery of Corrupted Low-Rank Matrices, 2010.
- Koren, Bell, Volinsky. Matrix Factorization Techniques for Recommender Systems. IEEE Computer, 2009.

---

**Author:** Dr. Kainat Rizwan
