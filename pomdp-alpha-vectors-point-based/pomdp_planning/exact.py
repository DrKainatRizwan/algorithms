"""Alpha-vector sets, LP-based pruning and exact value iteration.

The optimal finite-horizon value function is piecewise linear and convex,
``V(b) = max_alpha <alpha, b>``. Exact dynamic programming manipulates the set
of vectors directly and removes those that never attain the maximum.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import POMDP


@dataclass
class AlphaSet:
    """A set of alpha vectors, each tagged with the action that generated it."""

    vectors: np.ndarray
    actions: np.ndarray

    def __len__(self) -> int:
        return len(self.actions)

    def value(self, b: np.ndarray) -> float:
        return float(np.max(self.vectors @ b))

    def action(self, b: np.ndarray) -> int:
        return int(self.actions[np.argmax(self.vectors @ b)])

    def subset(self, idx: np.ndarray | list[int]) -> "AlphaSet":
        return AlphaSet(self.vectors[idx], self.actions[idx])


@dataclass
class ExactResult:
    """Output of exact value iteration."""

    alphas: AlphaSet
    iterations: int
    residual: float
    error_bound: float
    sizes: list[int] = field(default_factory=list)


def _simplex_max(A: np.ndarray, tol: float = 1e-11) -> tuple[float, np.ndarray]:
    """Solve ``max 1'y  s.t.  A y <= 1, y >= 0`` for a positive matrix ``A``.

    Returns the optimum and the dual solution. The origin is feasible, so no
    phase one is needed. Bland's rule takes over if pivoting stalls.
    """
    m, n = A.shape
    tab = np.zeros((m + 1, n + m + 1))
    tab[:m, :n] = A
    tab[:m, n:n + m] = np.eye(m)
    tab[:m, -1] = 1.0
    tab[m, :n] = -1.0
    basis = list(range(n, n + m))
    for it in range(50 * (m + n) + 1000):
        cost = tab[m, :-1]
        if it < 4 * (m + n):
            col = int(np.argmin(cost))
            if cost[col] >= -tol:
                break
        else:
            negative = np.flatnonzero(cost < -tol)
            if negative.size == 0:
                break
            col = int(negative[0])
        column = tab[:m, col]
        rows = np.flatnonzero(column > tol)
        if rows.size == 0:
            raise ArithmeticError("unbounded linear programme")
        ratios = tab[rows, -1] / column[rows]
        ties = rows[ratios <= ratios.min() + tol]
        row = int(min(ties, key=lambda r: basis[r]))
        tab[row] /= tab[row, col]
        factor = tab[:, col].copy()
        factor[row] = 0.0
        tab -= np.outer(factor, tab[row])
        basis[row] = col
    else:
        raise ArithmeticError("simplex iteration limit reached")
    return float(tab[m, -1]), tab[m, n:n + m].copy()


def max_advantage(w: np.ndarray, others: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute ``max_b min_u <w - u, b>`` over the probability simplex.

    A positive value means ``w`` strictly improves on ``others`` somewhere, and
    the returned belief is a witness. The problem is a zero-sum matrix game,
    shifted to have positive payoffs and solved through its column-player LP.
    """
    diff = w[None, :] - others
    shift = 1.0 - diff.min()
    total, duals = _simplex_max((diff + shift).T)
    duals = np.clip(duals, 0.0, None)
    b = duals / duals.sum()
    return 1.0 / total - shift, b


def undominated(vectors: np.ndarray, tol: float) -> list[int]:
    """Indices surviving pointwise-dominance elimination (keeps one duplicate)."""
    order = np.argsort(-vectors.sum(axis=1), kind="stable")
    stack = np.empty_like(vectors)
    kept: list[int] = []
    for i in order:
        if kept and (stack[:len(kept)] >= vectors[i] - tol).all(axis=1).any():
            continue
        stack[len(kept)] = vectors[i]
        kept.append(int(i))
    return kept


def _best_at(vectors: np.ndarray, indices: list[int], b: np.ndarray) -> int:
    """Index maximising ``<v, b>``, breaking ties by the larger component sum."""
    scores = vectors[indices] @ b
    ties = np.flatnonzero(scores >= scores.max() - 1e-12)
    if ties.size == 1:
        return indices[ties[0]]
    return max((indices[t] for t in ties), key=lambda i: tuple(vectors[i]))


def prune(alphas: AlphaSet, tol: float = 1e-9) -> AlphaSet:
    """Lark's filter: keep a minimal subset representing the same upper surface.

    Vectors whose maximal advantage is below ``tol`` are dropped.
    """
    V = alphas.vectors
    pending = undominated(V, tol)
    chosen: list[int] = []
    # Seed with the winners at the simplex corners: no LP required for these.
    for corner in np.eye(V.shape[1]):
        if not pending:
            break
        best = _best_at(V, pending, corner)
        if not chosen or V[best] @ corner > (V[chosen] @ corner).max() + tol:
            chosen.append(best)
            pending.remove(best)
    while pending:
        gain, b = max_advantage(V[pending[-1]], V[chosen])
        if gain <= tol:
            pending.pop()
            continue
        best = _best_at(V, pending, b)
        chosen.append(best)
        pending.remove(best)
    return alphas.subset(chosen)


def projections(model: POMDP, vectors: np.ndarray, a: int) -> np.ndarray:
    """``g[o, i, s] = gamma * sum_s' T(s'|s,a) Z(o|a,s') alpha_i(s')``."""
    weighted = model.Z[a].T[:, None, :] * vectors[None, :, :]
    return model.gamma * weighted @ model.T[a].T


def _exact_backup(model: POMDP, current: AlphaSet, tol: float) -> AlphaSet:
    """One Bellman backup by incremental pruning."""
    all_vectors, all_actions = [], []
    for a in range(model.n_actions):
        proj = projections(model, current.vectors, a)
        acc: np.ndarray | None = None
        for o in range(model.n_obs):
            gamma_o = prune(AlphaSet(proj[o], np.full(len(current), a)), tol).vectors
            if acc is None:
                acc = gamma_o
                continue
            cross = (acc[:, None, :] + gamma_o[None, :, :]).reshape(-1, model.n_states)
            acc = prune(AlphaSet(cross, np.full(len(cross), a)), tol).vectors
        assert acc is not None
        all_vectors.append(acc + model.R[:, a])
        all_actions.append(np.full(len(acc), a))
    return prune(AlphaSet(np.vstack(all_vectors), np.concatenate(all_actions)), tol)


def value_distance(first: AlphaSet, second: AlphaSet) -> float:
    """Exact sup-norm distance between two piecewise-linear convex functions."""
    gap = 0.0
    for p, q in ((first, second), (second, first)):
        for w in p.vectors:
            if np.min(np.max(w - q.vectors, axis=1)) <= gap:
                continue  # pointwise bound already below the incumbent
            gap = max(gap, max_advantage(w, q.vectors)[0])
    return gap


def incremental_pruning(model: POMDP, horizon: int = 1000, epsilon: float = 1e-3,
                        tol: float = 1e-9, check_every: int = 1) -> ExactResult:
    """Exact value iteration from the zero function.

    Stops at ``horizon`` backups or once the Bellman residual ``r`` certifies
    ``||V - V*|| <= gamma * r / (1 - gamma) <= epsilon``. ``error_bound`` is
    rigorous up to the accumulated pruning tolerance.
    """
    current = AlphaSet(np.zeros((1, model.n_states)), np.zeros(1, dtype=int))
    residual = np.inf
    sizes: list[int] = []
    it = 0
    for it in range(1, horizon + 1):
        new = _exact_backup(model, current, tol)
        sizes.append(len(new))
        if it % check_every == 0 or it == horizon:
            residual = value_distance(new, current)
        current = new
        if model.gamma * residual / (1 - model.gamma) <= epsilon:
            break
    bound = model.gamma * residual / (1 - model.gamma)
    return ExactResult(current, it, residual, bound, sizes)
