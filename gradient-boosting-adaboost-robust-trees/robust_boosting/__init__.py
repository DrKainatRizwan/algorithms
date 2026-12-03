"""Gradient boosting, AdaBoost and robustness analysis for tree ensembles."""

from .adaboost import AdaBoostClassifier
from .data import make_blobs, make_friedman, make_moons, make_xor, train_test_split
from .gbm import GradientBoosting
from .losses import LogisticLoss, SquaredLoss
from .robust import (
    adversarial_training,
    certified_accuracy,
    certified_margin_lower_bound,
    greedy_attack,
    robust_accuracy,
)
from .tree import Tree

__all__ = [
    "AdaBoostClassifier",
    "GradientBoosting",
    "LogisticLoss",
    "SquaredLoss",
    "Tree",
    "adversarial_training",
    "certified_accuracy",
    "certified_margin_lower_bound",
    "greedy_attack",
    "make_blobs",
    "make_friedman",
    "make_moons",
    "make_xor",
    "robust_accuracy",
    "train_test_split",
]
