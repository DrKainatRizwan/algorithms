# Conformal Prediction: Split, CQR, Jackknife+, CV+, Full Conformal and Adaptive Coverage

## Overview
Distribution-free uncertainty quantification in pure NumPy. Given exchangeable data, conformal methods turn any point predictor into prediction intervals or sets with a finite-sample marginal coverage guarantee. The package implements:

- **Split conformal** regression with absolute or locally normalised residual scores.
- **CQR** (conformalised quantile regression) on top of an IRLS pinball-loss quantile fit.
- **Jackknife+** and **CV+**, which reuse all data for both fitting and calibration.
- **Exact full conformal** for ridge regression using the affine-in-label residual trick.
- **Classification sets** with LAC and randomised APS scores, plus Mondrian (class-conditional) calibration.
- **Adaptive conformal inference** for online streams under distribution shift.

## How it works
For calibration scores s_1..s_n, the threshold is the ceil((n+1)(1-α))-th smallest score; a new point is covered with probability ≥ 1-α if it is exchangeable with the calibration data. Split conformal calibrates on a held-out half. CQR uses score max(q_lo - y, y - q_hi), so interval widths adapt to heteroscedasticity. Jackknife+ forms intervals from leave-one-out predictions μ_{-i}(x) ± R_i (guarantee 1-2α, typically ≈ 1-α); CV+ does the same with K folds. Full conformal refits with each candidate label; for ridge the residuals are r(y) = a + b·y, so a grid of candidates costs one hat matrix per test point. APS scores accumulate the probability mass of labels ranked above the true one (with randomisation), while Mondrian calibration thresholds each class separately. Adaptive conformal inference updates the working level as α_{t+1} = α_t + γ(α - err_t), which gives long-run coverage α even when the distribution shifts.

## Complexity
| Method | Fit | Predict (m points) |
|---|---|---|
| Split / CQR | one or two model fits + O(n log n) | O(m) |
| Jackknife+ | n refits, O(n·d³) for ridge | O(m·n log n) |
| CV+ | K refits | O(m·n log n) |
| Full conformal (ridge) | none | O(m·(n³ + n·G)) for G grid values |
| Adaptive | O(window) memory | O(window log window) per step |

Space is O(n) scores, plus n (jackknife+) or K (CV+) stored models.

## Usage
```python
import numpy as np
from conformal_pred import SplitConformalRegressor, CQR, JackknifePlus, data, coverage

rng = np.random.default_rng(0)
X, y, _ = data.hetero_regression(200, 4, rng)
Xt, yt, _ = data.hetero_regression(1000, 4, rng)
lo, hi = JackknifePlus(alpha=0.1).fit(X, y).predict_interval(Xt)
print(coverage(yt, lo, hi))
```

## Results
From `python examples/demo.py` (runs in about a second; 30 trials, n=200, heteroscedastic noise, target 0.90). "Worst-slice" is the minimum coverage across quartiles of the true noise level.

| Method | Coverage | Mean width | Worst-slice coverage |
|---|---|---|---|
| Split | 0.902 | 4.66 | 0.711 |
| Split, normalised | 0.903 | 4.52 | 0.862 |
| CQR | 0.897 | 4.26 | 0.834 |
| Jackknife+ | 0.901 | 4.58 | 0.709 |
| CV+ (10 folds) | 0.901 | 4.57 | 0.710 |

Classification (5 classes, 15 trials): LAC coverage 0.891 with mean set size 1.95; APS 0.886 / 2.12; Mondrian LAC 0.898 / 2.01.

Under a coefficient and noise shift at t=1000, a static window gives 0.878 coverage, while adaptive inference with γ=0.005 and γ=0.02 gives 0.898 and 0.899 against a target of 0.90. Full conformal with n=60 reaches 0.897 coverage.

Marginal coverage is the same for all methods, as the theory predicts. They differ in conditional behaviour: the methods that model the noise level (normalised scores, CQR) improve worst-slice coverage.

Run the tests with `python -m pytest -q`.

## References
- Vovk, Gammerman, Shafer. *Algorithmic Learning in a Random World*. Springer, 2005.
- Lei et al. Distribution-free predictive inference for regression. JASA, 2018.
- Romano, Patterson, Candès. Conformalized quantile regression. NeurIPS, 2019.
- Barber, Candès, Ramdas, Tibshirani. Predictive inference with the jackknife+. Annals of Statistics, 2021.
- Romano, Sesia, Candès. Classification with valid and adaptive coverage. NeurIPS, 2020.
- Gibbs, Candès. Adaptive conformal inference under distribution shift. NeurIPS, 2021.

---

**Author:** Dr. Kainat Rizwan
