"""Zero-suppressed decision diagrams for families of sets (Minato, 1993)."""

from __future__ import annotations

from typing import Iterator, Sequence

EMPTY = 0  # the family containing no set
BASE = 1  # the family containing only the empty set


class ZDD:
    """Families of subsets of ``{0, .., n-1}``; smaller elements are nearer the root."""

    def __init__(self, num_elements: int) -> None:
        self.n = num_elements
        self._nodes: list[tuple[int, int, int]] = [(num_elements, 0, 0)] * 2
        self._unique: dict[tuple[int, int, int], int] = {}
        self._cache: dict[tuple[str, int, int], int] = {}

    def mk(self, var: int, low: int, high: int) -> int:
        """Find or create a node, applying the zero-suppression rule."""
        if high == EMPTY:
            return low
        key = (var, low, high)
        u = self._unique.get(key)
        if u is None:
            u = len(self._nodes)
            self._nodes.append(key)
            self._unique[key] = u
        return u

    def single(self, elements: Sequence[int]) -> int:
        """Family holding exactly the set ``elements``."""
        u = BASE
        for e in sorted(set(elements), reverse=True):
            if not 0 <= e < self.n:
                raise ValueError(f"element {e} out of range")
            u = self.mk(e, EMPTY, u)
        return u

    def from_sets(self, sets: Sequence[Sequence[int]]) -> int:
        """Family built from an explicit list of sets."""
        family = EMPTY
        for s in sets:
            family = self.union(family, self.single(s))
        return family

    def _split(self, u: int, var: int) -> tuple[int, int]:
        v, low, high = self._nodes[u]
        return (low, high) if v == var else (u, EMPTY)

    def union(self, a: int, b: int) -> int:
        """Sets belonging to either family."""
        if a == b or b == EMPTY:
            return a
        if a == EMPTY:
            return b
        return self._binary("u", a, b, self.union)

    def intersection(self, a: int, b: int) -> int:
        """Sets belonging to both families."""
        if a == b:
            return a
        if EMPTY in (a, b):
            return EMPTY
        return self._binary("i", a, b, self.intersection)

    def difference(self, a: int, b: int) -> int:
        """Sets in ``a`` but not in ``b``."""
        if a == b or a == EMPTY:
            return EMPTY
        if b == EMPTY:
            return a
        return self._binary("d", a, b, self.difference)

    def _binary(self, tag: str, a: int, b: int, op) -> int:
        key = (tag, a, b)
        result = self._cache.get(key)
        if result is None:
            var = min(self._nodes[a][0], self._nodes[b][0])
            a0, a1 = self._split(a, var)
            b0, b1 = self._split(b, var)
            result = self.mk(var, op(a0, b0), op(a1, b1))
            self._cache[key] = result
        return result

    def join(self, a: int, b: int) -> int:
        """All unions ``x | y`` with ``x`` in ``a`` and ``y`` in ``b``."""
        if EMPTY in (a, b):
            return EMPTY
        if a == BASE:
            return b
        if b == BASE:
            return a
        key = ("j", a, b)
        result = self._cache.get(key)
        if result is None:
            var = min(self._nodes[a][0], self._nodes[b][0])
            a0, a1 = self._split(a, var)
            b0, b1 = self._split(b, var)
            with_var = self.union(
                self.join(a1, b1), self.union(self.join(a1, b0), self.join(a0, b1))
            )
            result = self.mk(var, self.join(a0, b0), with_var)
            self._cache[key] = result
        return result

    def _topological(self, root: int) -> list[int]:
        """Internal nodes under ``root`` with children listed before parents."""
        order: list[int] = []
        seen: set[int] = set()
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            u, expanded = stack.pop()
            if u <= BASE:
                continue
            if expanded:
                order.append(u)
            elif u not in seen:
                seen.add(u)
                stack.append((u, True))
                stack.append((self._nodes[u][1], False))
                stack.append((self._nodes[u][2], False))
        return order

    def size(self, root: int) -> int:
        """Number of internal nodes."""
        return len(self._topological(root))

    def count(self, root: int) -> int:
        """Exact number of sets in the family."""
        total = {EMPTY: 0, BASE: 1}
        for u in self._topological(root):
            _, low, high = self._nodes[u]
            total[u] = total[low] + total[high]
        return total[root]

    def best(self, root: int, weights: Sequence[float]) -> tuple[float, list[int]]:
        """Maximum-weight member of a non-empty family (linear-time DP)."""
        if root == EMPTY:
            raise ValueError("the family is empty")
        value = {EMPTY: float("-inf"), BASE: 0.0}
        take: dict[int, bool] = {}
        for u in self._topological(root):
            var, low, high = self._nodes[u]
            with_var = value[high] + weights[var]
            take[u] = with_var > value[low]
            value[u] = with_var if take[u] else value[low]
        chosen: list[int] = []
        u = root
        while u > BASE:
            var, low, high = self._nodes[u]
            if take[u]:
                chosen.append(var)
            u = high if take[u] else low
        return value[root], chosen

    def iter_sets(self, root: int) -> Iterator[frozenset[int]]:
        """Enumerate the members of the family."""
        if root == BASE:
            yield frozenset()
        elif root != EMPTY:
            var, low, high = self._nodes[root]
            yield from self.iter_sets(low)
            for s in self.iter_sets(high):
                yield s | {var}
