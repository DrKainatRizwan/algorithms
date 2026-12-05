"""Gaussian mixture models fitted by EM, with k-means initialisation and model selection."""

from .datasets import make_anisotropic, make_blobs, make_two_moons_noise
from .gmm import GaussianMixture
from .initialization import kmeans, kmeans_plusplus, random_responsibilities
from .metrics import adjusted_rand_index, match_means, purity
from .selection import SelectionResult, aic, bic, icl, n_parameters, select_components

__all__ = [
    "GaussianMixture",
    "kmeans",
    "kmeans_plusplus",
    "random_responsibilities",
    "make_blobs",
    "make_anisotropic",
    "make_two_moons_noise",
    "adjusted_rand_index",
    "purity",
    "match_means",
    "aic",
    "bic",
    "icl",
    "n_parameters",
    "select_components",
    "SelectionResult",
]
