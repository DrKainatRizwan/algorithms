"""Scalable kernel ridge regression: exact, Nystrom and random Fourier features."""

from .kernels import rbf_kernel, laplacian_kernel, polynomial_kernel, linear_kernel, median_bandwidth
from .exact import KernelRidge
from .nystrom import NystromKRR, nystrom_approximation, select_landmarks, ridge_leverage_scores
from .random_features import RandomFourierKRR, RandomFourierFeatures
from .solvers import conjugate_gradient, nystrom_preconditioner, solve_krr_pcg
from .data import make_regression_data, train_test_split, rmse

__all__ = [
    "rbf_kernel", "laplacian_kernel", "polynomial_kernel", "linear_kernel", "median_bandwidth",
    "KernelRidge", "NystromKRR", "nystrom_approximation", "select_landmarks",
    "ridge_leverage_scores", "RandomFourierKRR", "RandomFourierFeatures",
    "conjugate_gradient", "nystrom_preconditioner", "solve_krr_pcg",
    "make_regression_data", "train_test_split", "rmse",
]
