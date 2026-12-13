"""Compare robust regression estimators under increasing contamination."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from robust_fit import (breakdown_curve, circle_residuals, coef_error, contaminate, fit_circle,
                        huber, irls, lmeds, make_circle_data, make_line_data, ols, ransac,
                        ransac_linear, repeated_median, theil_sen, tukey)

TRUE = np.array([2.0, 1.0])
x, y = make_line_data(300, 2.0, 1.0, 0.2, seed=0)
X = x[:, None]

estimators = {
    "OLS": lambda X, y: (lambda r: np.r_[r.coef, r.intercept])(ols(X, y)),
    "Huber": lambda X, y: (lambda r: np.r_[r.coef, r.intercept])(irls(X, y, huber())),
    "Tukey": lambda X, y: (lambda r: np.r_[r.coef, r.intercept])(irls(X, y, tukey())),
    "RANSAC": lambda X, y: ransac_linear(X, y, 0.6, seed=0).model,
    "LMedS": lambda X, y: lmeds(X, y, 300, seed=0).model,
    "Theil-Sen": lambda X, y: np.array(theil_sen(X[:, 0], y)),
    "RepMedian": lambda X, y: np.array(repeated_median(X[:, 0], y)),
}
fr = [0.0, 0.1, 0.2, 0.3, 0.4]
print("Median coefficient error (true slope 2, intercept 1), vertical outliers")
print(f"{'estimator':<10}" + "".join(f"{f:>8.0%}" for f in fr))
for name, est in estimators.items():
    t0 = time.perf_counter()
    c = breakdown_curve(est, X, y, TRUE, fr, trials=5)
    print(f"{name:<10}" + "".join(f"{v:8.3f}" for v in c) + f"   ({time.perf_counter()-t0:.2f}s)")

print("\nWith 25% bad-leverage points")
for name in ("OLS", "Huber", "Tukey", "RANSAC", "LMedS"):
    c = breakdown_curve(estimators[name], X, y, TRUE, [0.25], trials=5, leverage=True)
    print(f"{name:<10}{c[0]:8.3f}")

P, mask = make_circle_data(400, outlier_fraction=0.5, seed=1)
r = ransac(P, fit_circle, circle_residuals, 3, 0.2, seed=0, max_iter=3000)
print(f"\nRANSAC circle (true 1,-2,3): {np.round(r.model, 3)}  "
      f"inliers={r.inliers.sum()}/{len(P)}  iterations={r.n_iter}")
