"""Evaluation metrics for intervals and prediction sets."""
from __future__ import annotations

import numpy as np


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo: np.ndarray, hi: np.ndarray) -> float:
    w = hi - lo
    return float(np.mean(w[np.isfinite(w)])) if np.isfinite(w).any() else float("inf")


def set_coverage(y: np.ndarray, sets: np.ndarray) -> float:
    return float(np.mean(sets[np.arange(len(y)), y]))


def mean_set_size(sets: np.ndarray) -> float:
    return float(sets.sum(axis=1).mean())


def worst_slice_coverage(covered: np.ndarray, score: np.ndarray, n_bins: int = 4) -> float:
    """Minimum coverage over quantile bins of ``score`` (e.g. set size or noise level)."""
    edges = np.quantile(score, np.linspace(0, 1, n_bins + 1))
    bins = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, n_bins - 1)
    return float(min(covered[bins == b].mean() for b in range(n_bins) if (bins == b).any()))
