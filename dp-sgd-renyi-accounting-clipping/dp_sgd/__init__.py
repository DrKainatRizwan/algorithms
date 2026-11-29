"""DP-SGD with per-sample clipping and Renyi differential privacy accounting."""

from .accountant import (
    rdp_gaussian,
    rdp_subsampled_gaussian,
    rdp_to_eps,
    compute_eps,
    noise_for_target_eps,
    strong_composition_eps,
)
from .data import make_blobs, make_rings, train_test_split, standardize
from .models import LogisticModel, MLPModel
from .trainer import DPSGDConfig, DPSGDTrainer, TrainResult
from .attacks import loss_threshold_attack, auc_score, empirical_epsilon_lower_bound

__all__ = [
    "rdp_gaussian", "rdp_subsampled_gaussian", "rdp_to_eps", "compute_eps",
    "noise_for_target_eps", "strong_composition_eps", "make_blobs", "make_rings",
    "train_test_split", "standardize", "LogisticModel", "MLPModel", "DPSGDConfig",
    "DPSGDTrainer", "TrainResult", "loss_threshold_attack", "auc_score",
    "empirical_epsilon_lower_bound",
]
