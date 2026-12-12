# Scalable Kernel Ridge Regression: Nyström Approximation, Random Fourier Features and Preconditioned CG

## Overview
Exact kernel ridge regression (KRR) costs O(n³) time and O(n²) memory. This project implements, from scratch with NumPy only, the main routes to scale it:

- **Exact KRR** via Cholesky, with closed-form leave-one-out residuals.
- **Nyström KRR** with uniform, ridge-leverage-score and kernel k-means++ (D²) landmark selection.
- **Random Fourier features** (Rahimi & Recht), including orthogonal random features.
- **Conjugate gradient** with a randomised Nyström preconditioner for solving the exact system iteratively.

## How it works
KRR solves `(K + nλI) α = y` and predicts `f(x) = k(x, X) α`.

*Nyström*: pick m landmarks S, form `C = K[:, S]`, `W = K[S, S]` and approximate `K ≈ C W⁺ Cᵀ`. Features `Φ = C W^{-1/2}` turn KRR into an m-dimensional primal ridge problem. The approximation error `K − CW⁺Cᵀ` is PSD, which the tests check.

*Random Fourier features*: by Bochner's theorem the Gaussian kernel is the expectation of `cos(wᵀ(x−y))` with `w ~ N(0, 2γI)`, so `z(x) = √(2/D) cos(Wx+b)` gives `z(x)ᵀz(y) ≈ k(x,y)`. Orthogonal blocks with chi-distributed norms reduce estimator variance.

*Preconditioned CG*: a randomised Nyström sketch of K gives `P = U Λ̂ Uᵀ + μI`; applying `P⁻¹` costs O(nr) and sharply cuts the iteration count when the spectrum decays fast.

## Complexity
| Method | Train time | Memory | Predict (per point) |
|---|---|---|---|
| Exact | O(n³) | O(n²) | O(nd) |
| Nyström | O(nm² + nmd) | O(nm) | O(md + m²) |
| Random features | O(nD² + nDd) | O(nD) | O(Dd) |
| PCG (rank r) | O(n²) per iter + O(n²r) setup | O(n²) | O(nd) |

## Usage
```python
from scalable_kernels import NystromKRR, RandomFourierKRR, KernelRidge, make_regression_data, train_test_split, rmse

X, y, _ = make_regression_data(2000, d=5, seed=0)
Xtr, Xte, ytr, yte = train_test_split(X, y)
model = NystromKRR(m=200, lam=1e-4, gamma=0.3, method="leverage").fit(Xtr, ytr)
print(rmse(model.predict(Xte), yte))
```
Run `python examples/demo.py` for the benchmark and `python -m pytest -q` for the tests.

## Results
Demo output (1500 train / 500 test points, d=5, noise 0.1, γ=0.3, λ=1e-4):

| Method | Test RMSE | Fit time |
|---|---|---|
| Exact | 0.1368 | 0.206 s |
| Nyström uniform m=50 | 0.3866 | 0.002 s |
| Nyström uniform m=200 | 0.1877 | 0.013 s |
| Nyström leverage m=100 | 0.2485 | 0.014 s |
| RFF D=200 | 0.2205 | 0.010 s |
| Orthogonal RFF D=200 | 0.1950 | 0.012 s |
| RFF D=800 | 0.1594 | 0.069 s |

Conjugate gradient to a relative residual of 1e-6 needs 102 iterations unpreconditioned and 38 with a rank-100 Nyström preconditioner.

## References
- C. Williams, M. Seeger. *Using the Nyström Method to Speed Up Kernel Machines*, NeurIPS 2001.
- A. Rahimi, B. Recht. *Random Features for Large-Scale Kernel Machines*, NeurIPS 2007.
- F. Yu et al. *Orthogonal Random Features*, NeurIPS 2016.
- A. Alaoui, M. Mahoney. *Fast Randomized Kernel Ridge Regression with Statistical Guarantees*, NeurIPS 2015.
- Z. Frangella, J. Tropp, M. Udell. *Randomized Nyström Preconditioning*, SIAM J. Matrix Anal. Appl., 2023.

---

**Author:** Dr. Kainat Rizwan
