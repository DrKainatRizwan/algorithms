"""Conformal prediction with finite-sample coverage guarantees (NumPy only)."""
from .models import Ridge, QuantileLinear, SoftmaxRegression
from .split import (conformal_quantile, SplitConformalRegressor, CQR,
                    SplitConformalClassifier)
from .resampling import JackknifePlus, CVPlus, full_conformal_ridge
from .adaptive import AdaptiveConformal
from .metrics import coverage, mean_width, set_coverage, mean_set_size, worst_slice_coverage
from . import data

__all__ = [
    "Ridge", "QuantileLinear", "SoftmaxRegression", "conformal_quantile",
    "SplitConformalRegressor", "CQR", "SplitConformalClassifier", "JackknifePlus",
    "CVPlus", "full_conformal_ridge", "AdaptiveConformal", "coverage",
    "mean_width", "set_coverage", "mean_set_size", "worst_slice_coverage", "data",
]
