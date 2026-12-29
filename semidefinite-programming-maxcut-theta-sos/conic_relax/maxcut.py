"""Max-Cut: Goemans-Williamson relaxation, rounding and triangle cutting planes."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .graphs import Graph
from .solver import Block, SDPProblem, solve_sdp

GW_RATIO = 0.8785672057848516
_SIGNS = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
Triangle = tuple[int, int, int, int]


@dataclass
class MaxCutResult:
    """A cut together with a certified upper bound on the optimum."""

    value: float
    side: np.ndarray
    upper_bound: float
    mean_rounded: float

    @property
    def ratio(self) -> float:
        """Achieved value divided by the upper bound."""
        return self.value / self.upper_bound if self.upper_bound > 0 else 1.0


def cut_value(graph: Graph, side: np.ndarray) -> float:
    """Total weight of edges whose endpoints get different signs."""
    s = np.where(np.asarray(side) > 0, 1.0, -1.0)
    return float(s @ graph.laplacian() @ s) / 4.0


def brute_force_maxcut(graph: Graph, limit: int = 22) -> tuple[float, np.ndarray]:
    """Exact Max-Cut by vectorised enumeration (vertex ``n-1`` fixed on one side)."""
    n = graph.n
    if n > limit:
        raise ValueError(f"brute force is limited to {limit} vertices")
    codes = np.arange(1 << max(n - 1, 0), dtype=np.int64)
    bits = ((codes[:, None] >> np.arange(n)) & 1).astype(np.int8)
    values = np.zeros(len(codes))
    for i, j in graph.edges():
        values += graph.weights[i, j] * (bits[:, i] != bits[:, j])
    best = int(np.argmax(values))
    return float(values[best]), np.where(bits[best] == 1, 1, -1)


def dual_bound(cost: np.ndarray, diagonal: np.ndarray) -> float:
    """Rigorous bound on ``max <cost, X>`` over correlation matrices ``X``.

    For any vector ``d``, ``<cost, X> = sum(d) + <cost - Diag(d), X>`` and the
    second term is at most ``n * lambda_max`` because ``tr X = n``.
    """
    top = float(np.linalg.eigvalsh(cost - np.diag(diagonal))[-1])
    return float(diagonal.sum() + len(diagonal) * max(top, 0.0))


def _relaxation(graph: Graph, triangles: list[Triangle],
                tol: float) -> tuple[np.ndarray, float]:
    """Solve the relaxation with triangle cuts; return ``X`` and a safe bound."""
    n, k = graph.n, len(triangles)
    quarter = graph.laplacian() / 4.0
    a = np.zeros((n + k, n, n))
    a[np.arange(n), np.arange(n), np.arange(n)] = 1.0
    slack = np.zeros((n + k, k))
    for t, (i, j, l, kind) in enumerate(triangles):
        for (u, v), s in zip(((i, j), (i, l), (j, l)), _SIGNS[kind]):
            a[n + t, u, v] = a[n + t, v, u] = s / 2.0
        slack[n + t, t] = -1.0
    b = np.concatenate([np.ones(n), -np.ones(k)])
    blocks = [Block(-quarter, a)]
    if k:
        blocks.append(Block(np.zeros(k), slack))
    res = solve_sdp(SDPProblem(blocks, b), tol=tol)
    # Multipliers of the inequalities must be non-negative for the bound to hold.
    mult = np.maximum(res.y[n:], 0.0)
    shifted = quarter + np.tensordot(mult, a[n:], axes=1)
    bound = dual_bound(shifted, -res.y[:n]) + float(mult.sum())
    return res.x[0], bound


def maxcut_sdp(graph: Graph, tol: float = 1e-8) -> tuple[np.ndarray, float]:
    """Goemans-Williamson relaxation: correlation matrix and certified bound."""
    return _relaxation(graph, [], tol)


def vectors_from_gram(x: np.ndarray) -> np.ndarray:
    """Unit rows ``V`` with ``V V^T`` approximately equal to ``x``."""
    values, vectors = np.linalg.eigh(x)
    v = vectors * np.sqrt(np.clip(values, 0.0, None))
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def local_search(graph: Graph, side: np.ndarray) -> np.ndarray:
    """Flip single vertices while the cut strictly improves."""
    s = np.where(np.asarray(side) > 0, 1, -1)
    w = graph.weights
    gain = s * (w @ s)
    while True:
        v = int(np.argmax(gain))
        if gain[v] <= 1e-12:
            return s
        s[v] = -s[v]
        gain = s * (w @ s)


def hyperplane_rounding(graph: Graph, vectors: np.ndarray, rounds: int = 100,
                        seed: int = 0, polish: bool = False,
                        ) -> tuple[float, np.ndarray, float]:
    """Random-hyperplane rounding.

    Returns the best value, its side vector and the mean value of the raw
    (unpolished) hyperplane cuts.
    """
    if rounds < 1:
        raise ValueError("rounds must be positive")
    rng = np.random.default_rng(seed)
    best_value, best_side, total = -np.inf, None, 0.0
    for _ in range(rounds):
        side = np.where(vectors @ rng.standard_normal(vectors.shape[1]) >= 0, 1, -1)
        value = cut_value(graph, side)
        total += value
        if polish:
            side = local_search(graph, side)
            value = cut_value(graph, side)
        if value > best_value:
            best_value, best_side = value, side
    return float(best_value), best_side, total / rounds


def goemans_williamson(graph: Graph, rounds: int = 100, seed: int = 0,
                       polish: bool = False) -> MaxCutResult:
    """Solve the relaxation and round it."""
    x, bound = maxcut_sdp(graph)
    value, side, mean = hyperplane_rounding(graph, vectors_from_gram(x), rounds, seed, polish)
    return MaxCutResult(value, side, bound, mean)


def violated_triangles(x: np.ndarray, limit: int,
                       threshold: float = 1e-5) -> list[Triangle]:
    """The most violated inequalities ``s1 X_ij + s2 X_il + s3 X_jl >= -1``."""
    found: list[tuple[float, Triangle]] = []
    for i, j, l in combinations(range(len(x)), 3):
        for kind, (a, b, c) in enumerate(_SIGNS):
            violation = -1.0 - (a * x[i, j] + b * x[i, l] + c * x[j, l])
            if violation > threshold:
                found.append((float(violation), (i, j, l, kind)))
    found.sort(key=lambda item: -item[0])
    return [t for _, t in found[:limit]]


def triangle_cutting_planes(graph: Graph, max_rounds: int = 8, per_round: int = 40,
                            ) -> tuple[np.ndarray, list[float]]:
    """Tighten the relaxation with triangle inequalities.

    Returns the final matrix and the sequence of certified upper bounds.
    """
    cuts: list[Triangle] = []
    x, bound = _relaxation(graph, cuts, 1e-8)
    bounds = [bound]
    for _ in range(max_rounds):
        new = [t for t in violated_triangles(x, len(cuts) + per_round) if t not in cuts]
        if not new:
            break
        cuts += new[:per_round]
        x, bound = _relaxation(graph, cuts, 1e-7)
        bounds.append(min(bound, bounds[-1]))
    return x, bounds
