"""Evasion attack, sound certification and adversarial training for tree ensembles.

Threat model: an L-infinity ball of radius ``eps`` around each input.  Models
must expose ``decision_function`` (positive means class 1) and
``tree_leaf_scores`` (per-tree scalar node contributions).

* :func:`greedy_attack` performs coordinate-wise search over threshold-induced
  cells.  A tree ensemble is piecewise constant, so only one value per cell
  matters.  For ensembles whose trees each use one feature (stumps) the score
  is additive over features and one pass is *exact*.
* :func:`certified_margin_lower_bound` lets every tree pick its worst reachable
  leaf independently.  This is sound but conservative for deeper trees.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def _signs(y: np.ndarray) -> np.ndarray:
    return 2.0 * np.asarray(y, float) - 1.0


def candidate_values(model, n_features: int, max_per_feature: int = 48) -> list[np.ndarray]:
    """Representative points (cell midpoints) for each feature's threshold partition."""
    thr: list[set[float]] = [set() for _ in range(n_features)]
    for tree, _ in model.tree_leaf_scores():
        for j, ts in tree.thresholds_by_feature().items():
            thr[j].update(ts)
    out = []
    for s in thr:
        t = np.array(sorted(s))
        if len(t) == 0:
            out.append(np.zeros(0))
            continue
        if len(t) > max_per_feature:
            t = t[np.linspace(0, len(t) - 1, max_per_feature).astype(int)]
        mids = 0.5 * (t[:-1] + t[1:])
        out.append(np.r_[t[0] - 1.0, mids, t[-1] + 1.0, t - 1e-9, t + 1e-9])
    return out


def greedy_attack(
    model, X: np.ndarray, y: np.ndarray, eps: float, rounds: int = 2, max_per_feature: int = 48
) -> np.ndarray:
    """Return adversarial points inside the eps-ball that minimise ``sign * score``."""
    X = np.asarray(X, float)
    s = _signs(y)
    Xa = X.copy()
    cur = s * model.decision_function(Xa)
    cands = candidate_values(model, X.shape[1], max_per_feature)
    for _ in range(rounds):
        changed = False
        for j in range(X.shape[1]):
            lo, hi = X[:, j] - eps, X[:, j] + eps
            values = [lo, hi, X[:, j]] + [np.clip(c, lo, hi) for c in cands[j]]
            for v in values:
                trial = Xa.copy()
                trial[:, j] = v
                sc = s * model.decision_function(trial)
                better = sc < cur - 1e-12
                if better.any():
                    Xa[better, j] = v[better]
                    cur = np.where(better, sc, cur)
                    changed = True
        if not changed:
            break
    return Xa


def certified_margin_lower_bound(model, X: np.ndarray, y: np.ndarray, eps: float) -> np.ndarray:
    """Sound lower bound on ``sign * score`` over the eps-ball (per-tree worst case)."""
    X = np.asarray(X, float)
    s = _signs(y)
    total = s * getattr(model, "bias", 0.0)
    total = np.full(len(X), float(total)) if np.ndim(total) == 0 else total
    for tree, leaf in model.tree_leaf_scores():

        def rec(node: int, rows: np.ndarray) -> np.ndarray:
            if tree.feature[node] < 0:
                return s[rows] * leaf[node]
            f, t = tree.feature[node], tree.threshold[node]
            xv = X[rows, f]
            out = np.full(len(rows), np.inf)
            gl = xv - eps <= t
            gr = xv + eps > t
            if gl.any():
                out[gl] = np.minimum(out[gl], rec(tree.left[node], rows[gl]))
            if gr.any():
                out[gr] = np.minimum(out[gr], rec(tree.right[node], rows[gr]))
            return out

        total = total + rec(0, np.arange(len(X)))
    return total


def clean_accuracy(model, X: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((model.decision_function(X) > 0).astype(int) == y))


def robust_accuracy(model, X: np.ndarray, y: np.ndarray, eps: float, **kw) -> float:
    """Empirical robust accuracy under :func:`greedy_attack` (an upper bound)."""
    Xa = greedy_attack(model, X, y, eps, **kw)
    return clean_accuracy(model, Xa, y)


def certified_accuracy(model, X: np.ndarray, y: np.ndarray, eps: float) -> float:
    """Fraction of points provably correct inside the ball (a lower bound)."""
    return float(np.mean(certified_margin_lower_bound(model, X, y, eps) > 0))


def adversarial_training(
    factory: Callable[[], object], X: np.ndarray, y: np.ndarray, eps: float, rounds: int = 3
):
    """Iterated augmentation: fit, attack the training set, add the attacks, refit."""
    Xt, yt = np.asarray(X, float), np.asarray(y)
    model = factory().fit(Xt, yt)
    for _ in range(rounds):
        Xa = greedy_attack(model, X, y, eps)
        Xt = np.vstack([Xt, Xa])
        yt = np.r_[yt, y]
        model = factory().fit(Xt, yt)
    return model
