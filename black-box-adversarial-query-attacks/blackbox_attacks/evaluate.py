"""Aggregate attack statistics over a set of clean inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .oracle import AttackResult, Classifier, Oracle

Attack = Callable[[Oracle, np.ndarray, int, int], AttackResult]


@dataclass
class AttackSummary:
    """Success rate and query/distortion statistics of an attack."""

    success_rate: float
    mean_queries: float
    median_queries: float
    median_l2: float
    max_linf: float
    results: list[AttackResult]


def select_correct(
    model: Classifier, x: np.ndarray, y: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """First ``n`` examples that the model classifies correctly."""
    idx = np.flatnonzero(model.logits(x).argmax(axis=1) == y)[:n]
    return x[idx], y[idx]


def evaluate_attack(
    attack: Attack,
    make_oracle: Callable[[], Oracle],
    x: np.ndarray,
    y: np.ndarray,
    max_l2: float | None = None,
) -> AttackSummary:
    """Run ``attack(oracle, x_i, y_i, i)`` with a fresh oracle for each input.

    Query and distortion statistics are taken over successful runs only. With
    ``max_l2`` a run counts as successful only within that distortion.
    """
    results = [attack(make_oracle(), xi, int(yi), i) for i, (xi, yi) in enumerate(zip(x, y))]
    wins = [r for r in results if r.success and (max_l2 is None or r.l2 <= max_l2)]
    nan = float("nan")
    return AttackSummary(
        success_rate=len(wins) / max(len(results), 1),
        mean_queries=float(np.mean([r.queries for r in wins])) if wins else nan,
        median_queries=float(np.median([r.queries for r in wins])) if wins else nan,
        median_l2=float(np.median([r.l2 for r in wins])) if wins else nan,
        max_linf=max((r.linf for r in wins), default=nan),
        results=results,
    )
