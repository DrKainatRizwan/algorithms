"""Discrete graphical models, benchmark generators and a brute-force oracle."""
from __future__ import annotations

import itertools
from typing import Mapping, Sequence

import numpy as np

from .factors import Factor, multiply_all


class DiscreteModel:
    """A product of factors: ``P(x) = prod_a f_a(x_a) / Z``."""

    def __init__(self, cards: Mapping[int, int], factors: Sequence[Factor]):
        self.cards: dict[int, int] = dict(cards)
        self.factors: list[Factor] = list(factors)
        for f in self.factors:
            for v, c in f.card.items():
                if self.cards.get(v) != c:
                    raise ValueError(f"factor disagrees with cardinality of {v}")

    @property
    def variables(self) -> list[int]:
        return sorted(self.cards)

    def neighbours(self) -> dict[int, set[int]]:
        """Interaction (moral) graph adjacency."""
        adj: dict[int, set[int]] = {v: set() for v in self.cards}
        for f in self.factors:
            for a in f.vars:
                adj[a].update(set(f.vars) - {a})
        return adj

    def with_evidence(self, evidence: Mapping[int, int]) -> "DiscreteModel":
        """Condition on evidence; observed variables disappear."""
        cards = {v: c for v, c in self.cards.items() if v not in evidence}
        return DiscreteModel(cards, [f.reduce(evidence) for f in self.factors])

    # ---------------- brute-force oracle (exponential) ----------------
    def joint(self) -> Factor:
        """Full unnormalised joint table (only for tiny models)."""
        full = Factor(self.variables, np.ones([self.cards[v] for v in self.variables]))
        return full.product(multiply_all(self.factors))

    def brute_partition(self) -> float:
        return self.joint().total()

    def brute_marginal(self, query: Sequence[int], evidence: Mapping[int, int] | None = None) -> Factor:
        """Exact normalised marginal over ``query`` given evidence."""
        j = self.joint().reduce(evidence or {})
        others = [v for v in j.vars if v not in query]
        return j.marginalize(others).normalize()

    def brute_map(self, evidence: Mapping[int, int] | None = None) -> tuple[dict[int, int], float]:
        """Exact MAP assignment (first maximiser) and its unnormalised value."""
        j = self.joint().reduce(evidence or {})
        flat = int(np.argmax(j.table))
        idx = np.unravel_index(flat, j.table.shape) if j.vars else ()
        return {v: int(i) for v, i in zip(j.vars, idx)}, float(j.table.max())

    def score(self, assignment: Mapping[int, int]) -> float:
        """Unnormalised probability of a full assignment."""
        p = 1.0
        for f in self.factors:
            p *= float(f.table[tuple(assignment[v] for v in f.vars)])
        return p


# ---------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------
def ising_grid(rows: int, cols: int, coupling: float, field: float = 0.1,
               rng: np.random.Generator | None = None) -> DiscreteModel:
    """Binary pairwise grid MRF with spins in {-1,+1}.

    Pairwise factor ``exp(J s_i s_j)`` and unary ``exp(h_i s_i)``, with
    ``h_i`` drawn from N(0, field^2). Loopy for rows, cols >= 2.
    """
    rng = rng or np.random.default_rng(0)
    spins = np.array([-1.0, 1.0])
    vid = lambda r, c: r * cols + c
    cards = {vid(r, c): 2 for r in range(rows) for c in range(cols)}
    pair = np.exp(coupling * np.outer(spins, spins))
    factors: list[Factor] = []
    for r in range(rows):
        for c in range(cols):
            factors.append(Factor([vid(r, c)], np.exp(rng.normal(0, field) * spins)))
            if c + 1 < cols:
                factors.append(Factor([vid(r, c), vid(r, c + 1)], pair))
            if r + 1 < rows:
                factors.append(Factor([vid(r, c), vid(r + 1, c)], pair))
    return DiscreteModel(cards, factors)


def random_tree(n: int, card: int = 3, rng: np.random.Generator | None = None) -> DiscreteModel:
    """Random tree-structured pairwise model (random recursive tree)."""
    rng = rng or np.random.default_rng(0)
    cards = {i: card for i in range(n)}
    factors = [Factor([0], rng.uniform(0.3, 1.7, card))]
    for i in range(1, n):
        parent = int(rng.integers(0, i))
        factors.append(Factor([parent, i], rng.uniform(0.1, 2.0, (card, card))))
    return DiscreteModel(cards, factors)


def chain(n: int, card: int = 2, rng: np.random.Generator | None = None) -> DiscreteModel:
    """Markov chain model with random pairwise potentials."""
    rng = rng or np.random.default_rng(0)
    cards = {i: card for i in range(n)}
    factors = [Factor([i, i + 1], rng.uniform(0.1, 2.0, (card, card))) for i in range(n - 1)]
    factors.append(Factor([0], rng.uniform(0.5, 1.5, card)))
    return DiscreteModel(cards, factors)


def random_factor_model(n: int, n_factors: int, max_arity: int = 3, card: int = 2,
                        rng: np.random.Generator | None = None) -> DiscreteModel:
    """Random model with higher-order factors (generally loopy)."""
    rng = rng or np.random.default_rng(0)
    cards = {i: card for i in range(n)}
    factors = []
    for _ in range(n_factors):
        k = int(rng.integers(2, max_arity + 1))
        scope = sorted(int(x) for x in rng.choice(n, size=k, replace=False))
        factors.append(Factor(scope, rng.uniform(0.2, 2.0, [card] * k)))
    return DiscreteModel(cards, factors)


def sprinkler_network() -> DiscreteModel:
    """Classic Cloudy/Sprinkler/Rain/WetGrass Bayesian network (vars 0..3).

    Built from conditional probability tables, so ``Z = 1``.
    """
    C, S, R, W = 0, 1, 2, 3
    p_c = Factor([C], np.array([0.5, 0.5]))
    p_s = Factor([C, S], np.array([[0.5, 0.5], [0.9, 0.1]]))
    p_r = Factor([C, R], np.array([[0.8, 0.2], [0.2, 0.8]]))
    p_w = np.zeros((2, 2, 2))
    p_w[0, 0] = [1.0, 0.0]
    p_w[0, 1] = [0.1, 0.9]
    p_w[1, 0] = [0.1, 0.9]
    p_w[1, 1] = [0.01, 0.99]
    return DiscreteModel({C: 2, S: 2, R: 2, W: 2}, [p_c, p_s, p_r, Factor([S, R, W], p_w)])


def all_assignments(cards: Mapping[int, int]):
    """Iterate over every joint assignment (dicts); for tiny models/tests."""
    vs = sorted(cards)
    for vals in itertools.product(*[range(cards[v]) for v in vs]):
        yield dict(zip(vs, vals))
