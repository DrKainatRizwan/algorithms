"""Clustering quality metrics."""

from __future__ import annotations

import numpy as np


def _contingency(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    return table


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index (Hubert & Arabie, 1985); 1 = identical partitions."""
    t = _contingency(np.asarray(a), np.asarray(b))
    n = t.sum()
    c2 = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sum_ij = c2(t).sum()
    sum_a = c2(t.sum(1)).sum()
    sum_b = c2(t.sum(0)).sum()
    expected = sum_a * sum_b / c2(n)
    max_idx = 0.5 * (sum_a + sum_b)
    if max_idx == expected:
        return 1.0
    return float((sum_ij - expected) / (max_idx - expected))


def purity(labels: np.ndarray, truth: np.ndarray) -> float:
    """Fraction of points belonging to the majority true class of their cluster."""
    t = _contingency(np.asarray(labels), np.asarray(truth))
    return float(t.max(1).sum() / t.sum())


def match_means(found: np.ndarray, true: np.ndarray) -> float:
    """Mean distance between each true centre and its nearest fitted centre."""
    d = np.linalg.norm(true[:, None, :] - found[None, :, :], axis=2)
    return float(d.min(1).mean())
