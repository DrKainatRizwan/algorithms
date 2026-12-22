"""Dynamic variable reordering by sifting (Rudell, 1993).

The primitive is an in-place swap of two adjacent levels.  Nodes are rewritten
rather than replaced, so every root handle keeps denoting the same function.
"""

from __future__ import annotations

from typing import Sequence

from .manager import BDD, TRUE


class Sifter:
    """Reference-counted reordering session over a fixed set of roots.

    Only functions reachable from ``roots`` survive; any other handle held by
    the caller becomes invalid once the session starts.
    """

    def __init__(self, bdd: BDD, roots: Sequence[int]) -> None:
        self.bdd = bdd
        bdd.collect_garbage(roots)
        self.ref: dict[int, int] = {}
        for table in bdd._unique:
            for (low, high), _ in table.items():
                self._incref(low)
                self._incref(high)
        for root in roots:
            self._incref(root)

    def _incref(self, u: int) -> None:
        if u > TRUE:
            self.ref[u] = self.ref.get(u, 0) + 1

    def _decref(self, u: int) -> None:
        if u <= TRUE:
            return
        self.ref[u] -= 1
        if self.ref[u] == 0:
            bdd = self.bdd
            var, low, high = bdd.node(u)
            del bdd._unique[var][(low, high)]
            del self.ref[u]
            bdd._free.append(u)
            self._decref(low)
            self._decref(high)

    def _child(self, var: int, low: int, high: int) -> int:
        """``mk`` that maintains reference counts and returns an owned handle."""
        if low == high:
            self._incref(low)
            return low
        existing = (low, high) in self.bdd._unique[var]
        u = self.bdd.mk(var, low, high)
        if not existing:
            self.ref[u] = 0
            self._incref(low)
            self._incref(high)
        self._incref(u)
        return u

    def swap(self, level: int) -> None:
        """Exchange the variables at ``level`` and ``level + 1``."""
        bdd = self.bdd
        bdd.clear_cache()  # freed ids may be reused
        x, y = bdd.var_at_level[level], bdd.var_at_level[level + 1]
        table_x = bdd._unique[x]
        interacting = [
            (key, u)
            for key, u in table_x.items()
            if any(c > TRUE and bdd._var[c] == y for c in key)
        ]
        for key, _ in interacting:
            del table_x[key]
        for (f0, f1), u in interacting:
            f00, f01 = bdd.cofactors(f0, y)
            f10, f11 = bdd.cofactors(f1, y)
            low = self._child(x, f00, f10)
            high = self._child(x, f01, f11)
            self._decref(f0)
            self._decref(f1)
            bdd._var[u], bdd._low[u], bdd._high[u] = y, low, high
            bdd._unique[y][(low, high)] = u
        bdd.var_at_level[level], bdd.var_at_level[level + 1] = y, x
        bdd.level_of_var[x], bdd.level_of_var[y] = level + 1, level

    def move(self, var: int, target: int) -> None:
        """Move ``var`` to level ``target`` through adjacent swaps."""
        level = self.bdd.level_of_var[var]
        while level < target:
            self.swap(level)
            level += 1
        while level > target:
            self.swap(level - 1)
            level -= 1

    def sift_variable(self, var: int, max_growth: float = 1.5) -> None:
        """Try ``var`` at every level and leave it at the best one found."""
        bdd = self.bdd
        start = bdd.level_of_var[var]
        bottom = bdd.num_vars - 1
        best_size, best_level = bdd.live_nodes(), start
        # Visit the nearer end first to limit the number of swaps.
        ends = [0, bottom] if start <= bottom - start else [bottom, 0]
        for end in ends:
            level = bdd.level_of_var[var]
            step = 1 if end > level else -1
            while level != end:
                self.swap(level if step == 1 else level - 1)
                level += step
                size = bdd.live_nodes()
                if size < best_size:
                    best_size, best_level = size, level
                elif size > max_growth * best_size:
                    break
        self.move(var, best_level)

    def run(self, max_growth: float = 1.5, max_passes: int = 4) -> int:
        """Sift all variables until no pass improves; return the final size."""
        bdd = self.bdd
        for _ in range(max_passes):
            before = bdd.live_nodes()
            order = sorted(range(bdd.num_vars), key=lambda v: -len(bdd._unique[v]))
            for var in order:
                self.sift_variable(var, max_growth)
            if bdd.live_nodes() >= before:
                break
        bdd.clear_cache()
        return bdd.live_nodes()


def sift(bdd: BDD, roots: Sequence[int], max_growth: float = 1.5) -> int:
    """Reorder ``bdd`` to shrink ``roots``; return the shared node count."""
    return Sifter(bdd, roots).run(max_growth)
