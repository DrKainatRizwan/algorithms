"""Lovasz theta number, Schrijver's strengthening and exact independent sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graphs import Graph
from .solver import Block, SDPProblem, solve_sdp


@dataclass
class ThetaResult:
    """Value of the theta SDP and the optimal primal matrix."""

    value: float
    matrix: np.ndarray
    status: str


def lovasz_theta(graph: Graph, schrijver: bool = False, tol: float = 1e-8) -> ThetaResult:
    """``theta(G) = max <J, X>`` with ``tr X = 1``, ``X_ij = 0`` on edges, ``X`` PSD.

    With ``schrijver=True`` the non-edge entries are also constrained to be
    non-negative, giving the tighter bound theta' on the independence number.
    """
    n = graph.n
    edges = graph.edges()
    free = [(i, j) for i in range(n) for j in range(i + 1, n)
            if graph.weights[i, j] == 0] if schrijver else []
    m = 1 + len(edges) + len(free)
    a = np.zeros((m, n, n))
    a[0] = np.eye(n)
    for k, (i, j) in enumerate(edges + free, start=1):
        a[k, i, j] = a[k, j, i] = 0.5
    b = np.zeros(m)
    b[0] = 1.0
    blocks = [Block(-np.ones((n, n)), a)]
    if free:
        slack = np.zeros((m, len(free)))
        slack[1 + len(edges):] = -np.eye(len(free))
        blocks.append(Block(np.zeros(len(free)), slack))
    res = solve_sdp(SDPProblem(blocks, b), tol=tol)
    return ThetaResult(-res.primal_objective, res.x[0], res.status)


def independence_number(graph: Graph) -> list[int]:
    """A maximum independent set by bitmask branch and bound."""
    n = graph.n
    neighbours = [sum(1 << j for j in range(n) if graph.weights[i, j] != 0) for i in range(n)]
    best = 0

    def clique_cover_bound(cand: int) -> int:
        """Greedy partition of the candidates into cliques."""
        count = 0
        while cand:
            v = (cand & -cand).bit_length() - 1
            cand &= ~(1 << v)
            common = cand & neighbours[v]
            while common:
                u = (common & -common).bit_length() - 1
                cand &= ~(1 << u)
                common &= neighbours[u]
            count += 1
        return count

    def search(chosen: int, cand: int) -> None:
        nonlocal best
        if not cand:
            if chosen.bit_count() > best.bit_count():
                best = chosen
            return
        if chosen.bit_count() + clique_cover_bound(cand) <= best.bit_count():
            return
        v = max((i for i in range(n) if cand >> i & 1),
                key=lambda i: (neighbours[i] & cand).bit_count())
        bit = 1 << v
        search(chosen | bit, cand & ~bit & ~neighbours[v])
        search(chosen, cand & ~bit)

    search(0, (1 << n) - 1)
    return [i for i in range(n) if best >> i & 1]
