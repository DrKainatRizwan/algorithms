"""Empirical privacy auditing: loss-threshold membership inference."""
from __future__ import annotations

import math

import numpy as np


def auc_score(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """AUC via the Mann-Whitney rank statistic (ties count one half)."""
    allv = np.concatenate([scores_pos, scores_neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n1, n0 = len(scores_pos), len(scores_neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def loss_threshold_attack(model, x_members, y_members, x_non, y_non) -> dict:
    """Yeom et al. attack: predict 'member' when the loss is small.

    Returns the AUC and the best balanced accuracy over all thresholds.
    """
    lm = model.losses(x_members, y_members)
    ln = model.losses(x_non, y_non)
    auc = auc_score(-lm, -ln)
    thresholds = np.unique(np.concatenate([lm, ln]))
    tpr = np.array([(lm <= t).mean() for t in thresholds])
    fpr = np.array([(ln <= t).mean() for t in thresholds])
    return {"auc": auc, "advantage": float(np.max(tpr - fpr)),
            "balanced_acc": float(np.max(0.5 * (tpr + 1 - fpr)))}


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def empirical_epsilon_lower_bound(loss_in: np.ndarray, loss_out: np.ndarray,
                                  delta: float = 1e-5) -> float:
    """Statistical lower bound on eps from a threshold test (Jagielski et al. 2020 style).

    Any (eps, delta)-DP mechanism satisfies TPR <= e^eps * FPR + delta, so
    eps >= log((TPR - delta) / FPR).  Wilson 95% intervals make the bound conservative.
    """
    best = 0.0
    n_in, n_out = len(loss_in), len(loss_out)
    for t in np.unique(np.concatenate([loss_in, loss_out])):
        tpr_lo, _ = _wilson(int((loss_in <= t).sum()), n_in)
        _, fpr_hi = _wilson(int((loss_out <= t).sum()), n_out)
        if tpr_lo - delta > 0 and fpr_hi > 0:
            best = max(best, math.log((tpr_lo - delta) / fpr_hi))
    return best
