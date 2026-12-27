"""Auditing unlearning with a per-example likelihood-ratio attack (LiRA).

For every audited point, shadow models trained with and without it give two
Gaussians over the logit-scaled confidence.  The log likelihood ratio of a
released model's confidence then scores "was this point used?".  A successful
unlearning method should leave the auditor at chance (Carlini et al. 2022).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .data import Dataset

Trainer = Callable[[Dataset, np.random.Generator], np.ndarray]


def margin_statistic(w: np.ndarray, data: Dataset) -> np.ndarray:
    """``log(p / (1 - p))`` of the true class, which for logistic models is y w.x."""
    return data.y * (data.X @ w)


def auc(member_scores: np.ndarray, non_member_scores: np.ndarray) -> float:
    """Probability that a member outscores a non-member (ties count half)."""
    m = np.asarray(member_scores)[:, None]
    n = np.asarray(non_member_scores)[None, :]
    return float(np.mean((m > n) + 0.5 * (m == n)))


def tpr_at_fpr(
    member_scores: np.ndarray, non_member_scores: np.ndarray, fpr: float
) -> float:
    """True-positive rate at the strictest threshold with FPR at most ``fpr``."""
    ordered = np.sort(np.asarray(non_member_scores))[::-1]
    allowed = int(np.floor(fpr * ordered.size))
    if allowed >= ordered.size:
        return 1.0
    return float(np.mean(np.asarray(member_scores) > ordered[allowed]))


class LiRAAuditor:
    """Likelihood-ratio membership test for a chosen set of target points."""

    def __init__(
        self,
        data: Dataset,
        targets: np.ndarray,
        trainer: Trainer,
        shadows: int = 64,
        seed: int = 0,
    ) -> None:
        """Train shadow models in which each target is present exactly half the time.

        Non-target points are always included, matching an auditor who knows
        the rest of the training set.
        """
        if shadows < 4 or shadows % 2:
            raise ValueError("shadows must be an even number of at least 4")
        rng = np.random.default_rng(seed)
        self.data = data
        self.targets = np.asarray(targets, dtype=int)
        half = np.arange(shadows) < shadows // 2
        included = np.array([rng.permutation(half) for _ in self.targets]).T
        stats = np.empty((shadows, self.targets.size))
        probe = data.subset(self.targets)
        for s in range(shadows):
            keep = np.ones(len(data), dtype=bool)
            keep[self.targets[~included[s]]] = False
            stats[s] = margin_statistic(trainer(data.subset(keep), rng), probe)
        cols = range(self.targets.size)
        self.mean_in = np.array([stats[included[:, j], j].mean() for j in cols])
        self.mean_out = np.array([stats[~included[:, j], j].mean() for j in cols])
        # A variance pooled over targets is far more stable with few shadows.
        residual = stats - np.where(included, self.mean_in, self.mean_out)
        self.std = float(np.sqrt(np.mean(residual**2)) + 1e-12)

    def scores(self, w: np.ndarray) -> np.ndarray:
        """Log likelihood ratio (member versus non-member) for each target."""
        x = margin_statistic(w, self.data.subset(self.targets))
        z_in = (x - self.mean_in) / self.std
        z_out = (x - self.mean_out) / self.std
        return 0.5 * (z_out**2 - z_in**2)
