"""Robust regression from scratch: M-estimators, RANSAC, LMedS and Theil-Sen."""
from .data import make_line_data, make_linear_data, make_circle_data, contaminate
from .losses import LOSSES, Loss, huber, tukey, cauchy, welsch, mad_scale
from .mestimator import MEstimatorResult, irls, ols, l1_regression
from .ransac import RANSACResult, ransac, lmeds, ransac_linear, required_iterations
from .models import fit_line_total, fit_circle, circle_residuals
from .theilsen import theil_sen, repeated_median, theil_sen_multivariate
from .diagnostics import hat_values, breakdown_curve, coef_error

__all__ = [n for n in dir() if not n.startswith("_")]
