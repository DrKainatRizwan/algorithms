# Gaussian Mixture Models: EM, Covariance Structures and Model Selection

## Overview

A from-scratch NumPy implementation of Gaussian mixture models fitted by Expectation-Maximisation. It supports full, diagonal, spherical and tied covariances, k-means++ and random initialisation, multiple restarts, covariance regularisation, AIC/BIC/ICL model selection over `(K, covariance type)`, sampling, and likelihood-based anomaly scoring.

Modules in `mixture_em/`: `densities` (stable log-pdfs via Cholesky, log-sum-exp), `initialization` (k-means++, Lloyd), `gmm` (EM), `selection` (information criteria, grid search), `metrics` (ARI, purity), `datasets` (synthetic generators).

## How it works

The model is p(x) = sum_k pi_k N(x | mu_k, Sigma_k). EM maximises the log-likelihood by alternating:

- **E-step:** responsibilities r_ik = pi_k N(x_i | mu_k, Sigma_k) / p(x_i), computed in log space.
- **M-step:** N_k = sum_i r_ik, pi_k = N_k / n, mu_k = sum_i r_ik x_i / N_k, and Sigma_k as the responsibility-weighted scatter (restricted to the chosen structure; tied pools all components). A ridge `reg_covar` keeps covariances positive definite.

The log-likelihood never decreases (checked by a test). BIC = -2 log L + p log n uses the exact free-parameter count p for each covariance type; ICL adds an entropy penalty favouring well-separated clusters.

## Complexity

Per EM iteration: O(n K d^2 + K d^3) for full covariances (O(n K d) for diagonal/spherical); memory O(n K + K d^2). Model selection multiplies this by the grid size and number of restarts.

## Usage

```python
import numpy as np
from mixture_em import GaussianMixture, make_blobs, select_components

X, y = make_blobs(600, np.array([[0, 0], [6, 6], [-6, 6]]), 1.0, np.random.default_rng(1))
res = select_components(X, range(1, 6), ("full", "diag"), criterion="bic")
gmm = res.best_model
labels = gmm.predict(X)
scores = gmm.score_samples(X)          # low values => anomalies
```

Run `python -m pytest -q` for the tests and `python examples/demo.py` for the demo.

## Results

From `examples/demo.py` (1200 points, 4 anisotropic components, seed 0):

| Covariance | Iterations | Mean log-lik | BIC | ARI |
|-----------|-----------|-------------|-----|-----|
| full | 3 | -2.3835 | 5883.5 | 1.000 |
| diag | 4 | -3.6531 | 8902.3 | 1.000 |
| spherical | 4 | -3.8688 | 9391.6 | 1.000 |
| tied | 4 | -3.8037 | 9228.1 | 0.991 |

- k-means++ initialisation converged in 3.0 iterations on average versus 28.0 for random soft assignments (10 seeds); both reached the same best log-likelihood.
- BIC with full covariances is minimised at the true K=4 (5883.5, versus 5913.1 at K=5).
- With a 1% log-likelihood threshold, 1.0% of inliers and 97.0% of uniform background outliers were flagged.
- On two moons (non-Gaussian), 2 components give ARI 0.246 and 6 give 0.332, illustrating that mixtures model density rather than arbitrary cluster shapes.

## References

- Dempster, Laird & Rubin, "Maximum likelihood from incomplete data via the EM algorithm", JRSS B, 1977.
- Bishop, *Pattern Recognition and Machine Learning*, Ch. 9, Springer, 2006.
- Arthur & Vassilvitskii, "k-means++: the advantages of careful seeding", SODA 2007.
- Schwarz, "Estimating the dimension of a model", Annals of Statistics, 1978.
- Biernacki, Celeux & Govaert, "Assessing a mixture model for clustering with the integrated completed likelihood", IEEE TPAMI, 2000.

---

**Author:** Dr. Kainat Rizwan
