"""Discrete factors (potential tables) with the operations inference needs."""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np


class Factor:
    """A non-negative table over an ordered tuple of discrete variables.

    ``table`` has one axis per variable, in the order given by ``vars``.
    A factor with no variables is a scalar.
    """

    __slots__ = ("vars", "table")

    def __init__(self, variables: Sequence[int], table: np.ndarray | float):
        self.vars: tuple[int, ...] = tuple(variables)
        self.table: np.ndarray = np.asarray(table, dtype=float)
        if self.table.ndim != len(self.vars):
            raise ValueError("table rank must equal number of variables")
        if len(set(self.vars)) != len(self.vars):
            raise ValueError("duplicate variable in factor scope")

    # ------------------------------------------------------------------
    @property
    def card(self) -> dict[int, int]:
        """Mapping variable -> cardinality."""
        return {v: self.table.shape[i] for i, v in enumerate(self.vars)}

    def copy(self) -> "Factor":
        return Factor(self.vars, self.table.copy())

    def _aligned(self, all_vars: Sequence[int], cards: Mapping[int, int]) -> np.ndarray:
        """Return the table reshaped/broadcast-ready for ``all_vars`` ordering."""
        pos = [all_vars.index(v) for v in self.vars]
        order = np.argsort(pos)
        t = self.table.transpose(order) if len(order) else self.table
        shape = [cards[v] if v in self.vars else 1 for v in all_vars]
        return t.reshape(shape)

    # ------------------------------------------------------------------
    def product(self, other: "Factor") -> "Factor":
        """Pointwise product over the union of scopes."""
        cards = {**other.card, **self.card}
        for v, c in other.card.items():
            if cards[v] != c:
                raise ValueError(f"cardinality mismatch for variable {v}")
        all_vars = list(self.vars) + [v for v in other.vars if v not in self.vars]
        t = self._aligned(all_vars, cards) * other._aligned(all_vars, cards)
        return Factor(all_vars, t)

    def __mul__(self, other: "Factor") -> "Factor":
        return self.product(other)

    def divide(self, other: "Factor") -> "Factor":
        """Pointwise division (0/0 := 0); ``other`` scope must be a subset."""
        if not set(other.vars) <= set(self.vars):
            raise ValueError("divisor scope must be a subset")
        cards = self.card
        d = other._aligned(list(self.vars), cards)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d == 0, 0.0, self.table / np.where(d == 0, 1.0, d))
        return Factor(self.vars, t)

    def _axes(self, vs: Iterable[int]) -> tuple[int, ...]:
        vs = set(vs)
        return tuple(i for i, v in enumerate(self.vars) if v in vs)

    def marginalize(self, vs: Iterable[int]) -> "Factor":
        """Sum out the variables ``vs`` (ignoring those not in scope)."""
        axes = self._axes(vs)
        keep = [v for i, v in enumerate(self.vars) if i not in axes]
        return Factor(keep, self.table.sum(axis=axes) if axes else self.table)

    def maximize(self, vs: Iterable[int]) -> "Factor":
        """Max out the variables ``vs``."""
        axes = self._axes(vs)
        keep = [v for i, v in enumerate(self.vars) if i not in axes]
        return Factor(keep, self.table.max(axis=axes) if axes else self.table)

    def argmax_over(self, v: int) -> np.ndarray:
        """Argmax along variable ``v``; result has the remaining axes."""
        return np.argmax(self.table, axis=self.vars.index(v))

    def reduce(self, evidence: Mapping[int, int]) -> "Factor":
        """Condition on ``evidence`` (variables outside scope are ignored)."""
        idx = tuple(evidence[v] if v in evidence else slice(None) for v in self.vars)
        keep = [v for v in self.vars if v not in evidence]
        return Factor(keep, self.table[idx])

    def total(self) -> float:
        return float(self.table.sum())

    def normalize(self) -> "Factor":
        """Return a copy scaled to sum to one."""
        z = self.table.sum()
        if z <= 0:
            raise ValueError("cannot normalise a zero factor")
        return Factor(self.vars, self.table / z)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Factor(vars={self.vars}, shape={self.table.shape})"


def ones(variables: Sequence[int], cards: Mapping[int, int]) -> Factor:
    """The all-ones factor over ``variables``."""
    return Factor(variables, np.ones([cards[v] for v in variables]))


def indicator(var: int, card: int, value: int) -> Factor:
    """Evidence indicator: 1 at ``value`` and 0 elsewhere."""
    t = np.zeros(card)
    t[value] = 1.0
    return Factor([var], t)


def multiply_all(factors: Iterable[Factor]) -> Factor:
    """Product of an iterable of factors (scalar 1 for an empty iterable)."""
    out = Factor([], 1.0)
    for f in factors:
        out = out.product(f)
    return out
