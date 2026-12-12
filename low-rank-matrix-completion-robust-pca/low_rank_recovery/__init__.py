"""Low-rank matrix completion and robust PCA implemented from scratch."""
from .data import (low_rank_matrix, random_mask, sparse_corruption, rmse,
                   relative_error, incoherence, synthetic_ratings)
from .proximal import soft_threshold, svt_operator, nuclear_norm, effective_rank
from .completion import svt_complete, als_complete, soft_impute, CompletionResult
from .rpca import pcp_alm, pcp_apg, RPCAResult
from .video import background_foreground

__all__ = [
    "low_rank_matrix", "random_mask", "sparse_corruption", "rmse",
    "relative_error", "incoherence", "synthetic_ratings", "soft_threshold",
    "svt_operator", "nuclear_norm", "effective_rank", "svt_complete",
    "als_complete", "soft_impute", "CompletionResult", "pcp_alm", "pcp_apg",
    "RPCAResult", "background_foreground",
]
