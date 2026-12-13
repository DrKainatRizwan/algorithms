# Robust Regression: M-Estimators, RANSAC, LMedS and Theil-Sen

## Overview
From-scratch NumPy implementations of the classical robust-fitting toolbox: IRLS M-estimators (Huber, Tukey bisquare, Cauchy, Welsch), L1 regression, a generic RANSAC driver (count and MSAC scoring, adaptive iteration budget) usable for lines, hyperplanes and circles, Least Median of Squares, and the Theil-Sen / Siegel repeated-median estimators. Utilities generate vertical and bad-leverage contamination and measure empirical breakdown curves.

## How it works
- **M-estimation** minimises `sum rho(r_i / s)`. IRLS solves a weighted least-squares problem with `w(u) = psi(u)/u`, re-estimating the scale `s` by the normalised MAD each sweep. Redescending losses (Tukey, Cauchy, Welsch) are non-convex, so they are initialised from an L1 fit.
- **RANSAC** repeatedly fits a minimal sample, scores the hypothesis (inlier count or truncated squared error, MSAC), and shrinks the trial budget with `N = log(1-p) / log(1-w^s)`. The best consensus set is refit.
- **LMedS** minimises the median squared residual over elemental subsets (no threshold; ~50% breakdown), followed by a reweighted LS step.
- **Theil-Sen** takes the median of all pairwise slopes (~29% breakdown); **repeated median** takes the median of per-point median slopes (~50%). A multivariate variant takes coordinate-wise medians of exact fits on random subsets.

## Complexity
| Method | Time | Space |
|---|---|---|
| IRLS | O(k n p^2) for k sweeps | O(np) |
| RANSAC | O(N (n + fit)) | O(n) |
| LMedS | O(T n p) plus median selection | O(n) |
| Theil-Sen / repeated median (as implemented) | O(n^2) | O(n^2) |

## Usage
```python
import numpy as np
from robust_fit import make_line_data, contaminate, irls, tukey, ransac_linear

x, y = make_line_data(300, slope=2.0, intercept=1.0, seed=0)
X, yc, mask = contaminate(x[:, None], y, fraction=0.3)
fit = irls(X, yc, tukey())
print(fit.coef, fit.intercept)          # ~2.0, ~1.0
print(ransac_linear(X, yc, threshold=0.6).model)
```
Run the tests with `python -m pytest -q` and the demo with `python examples/demo.py`.

## Results
Median coefficient error (true slope 2, intercept 1; n=300; 5 trials; vertical outliers):

| Estimator | 0% | 10% | 20% | 30% | 40% |
|---|---|---|---|---|---|
| OLS | 0.003 | 1.426 | 0.900 | 0.507 | 1.472 |
| Huber | 0.004 | 0.012 | 0.013 | 0.010 | 0.041 |
| Tukey | 0.006 | 0.007 | 0.010 | 0.007 | 0.012 |
| RANSAC | 0.007 | 0.009 | 0.013 | 0.014 | 0.011 |
| LMedS | 0.010 | 0.009 | 0.013 | 0.009 | 0.010 |
| Theil-Sen | 0.002 | 0.013 | 0.007 | 0.014 | 0.013 |
| Repeated median | 0.002 | 0.013 | 0.007 | 0.015 | 0.017 |

With 25% bad-leverage points OLS errs by 1.312 while Tukey, RANSAC and LMedS stay below 0.011. RANSAC recovers a circle (true centre (1,-2), radius 3) from 50% clutter as (0.997, -1.987, 3.004) in 33 iterations.

## References
- Fischler & Bolles, "Random Sample Consensus", CACM 1981.
- Rousseeuw, "Least Median of Squares Regression", JASA 1984.
- Huber, *Robust Statistics*, Wiley 1981; Maronna, Martin & Yohai, *Robust Statistics: Theory and Methods*, 2006.
- Theil (1950); Sen, JASA 1968; Siegel, Biometrika 1982 (repeated medians).
- Torr & Zisserman, "MLESAC", CVIU 2000 (MSAC scoring).

---

**Author:** Dr. Kainat Rizwan
