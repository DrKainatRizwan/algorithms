"""Reduced ordered binary decision diagrams (Bryant, 1986).

A function is identified by an integer node handle.  Because diagrams are
reduced and share one unique table, two handles from the same manager are
equal if and only if they denote the same Boolean function.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Mapping, Sequence

FALSE = 0
TRUE = 1


class BDD:
    """Manager owning the node store, unique tables and operation caches.

    Variables are integers ``0 .. num_vars - 1``.  Their position in the
    diagram (the *level*, 0 being the root side) is kept separately so that
    the order can change while handles stay valid.
    """

    def __init__(self, num_vars: int = 0) -> None:
        self._var: list[int] = [-1, -1]
        self._low: list[int] = [0, 1]
        self._high: list[int] = [0, 1]
        self._free: list[int] = []
        self._unique: list[dict[tuple[int, int], int]] = []
        self.level_of_var: list[int] = []
        self.var_at_level: list[int] = []
        self._cache: dict[tuple, int] = {}
        for _ in range(num_vars):
            self.add_var()

    # ------------------------------------------------------------------ basics
    @property
    def num_vars(self) -> int:
        """Number of declared variables."""
        return len(self._unique)

    def add_var(self) -> int:
        """Declare a new variable at the bottom of the order; return its index."""
        index = len(self._unique)
        self._unique.append({})
        self.level_of_var.append(index)
        self.var_at_level.append(index)
        return index

    def var(self, index: int) -> int:
        """Return the function equal to variable ``index``."""
        if not 0 <= index < self.num_vars:
            raise ValueError(f"unknown variable {index}")
        return self.mk(index, FALSE, TRUE)

    def node(self, u: int) -> tuple[int, int, int]:
        """Return ``(variable, low, high)`` of an internal node."""
        if u <= TRUE:
            raise ValueError("terminals have no children")
        return self._var[u], self._low[u], self._high[u]

    def level(self, u: int) -> int:
        """Level of the node's variable; terminals sit below every variable."""
        return self.num_vars if u <= TRUE else self.level_of_var[self._var[u]]

    def mk(self, var: int, low: int, high: int) -> int:
        """Find or create the reduced node ``(var, low, high)``."""
        if low == high:
            return low
        table = self._unique[var]
        key = (low, high)
        found = table.get(key)
        if found is not None:
            return found
        if self._free:
            u = self._free.pop()
            self._var[u], self._low[u], self._high[u] = var, low, high
        else:
            u = len(self._var)
            self._var.append(var)
            self._low.append(low)
            self._high.append(high)
        table[key] = u
        return u

    def cofactors(self, u: int, var: int) -> tuple[int, int]:
        """Cofactors of ``u`` with respect to a variable at or above its root."""
        if u > TRUE and self._var[u] == var:
            return self._low[u], self._high[u]
        return u, u

    # ------------------------------------------------------------- connectives
    def ite(self, f: int, g: int, h: int) -> int:
        """If-then-else ``f g + f' h``, the universal binary operator."""
        if f == TRUE:
            return g
        if f == FALSE:
            return h
        if g == h:
            return g
        if g == TRUE and h == FALSE:
            return f
        key = ("ite", f, g, h)
        result = self._cache.get(key)
        if result is None:
            var = self.var_at_level[min(self.level(f), self.level(g), self.level(h))]
            f0, f1 = self.cofactors(f, var)
            g0, g1 = self.cofactors(g, var)
            h0, h1 = self.cofactors(h, var)
            result = self.mk(var, self.ite(f0, g0, h0), self.ite(f1, g1, h1))
            self._cache[key] = result
        return result

    def not_(self, f: int) -> int:
        """Negation."""
        return self.ite(f, FALSE, TRUE)

    def and_(self, *fs: int) -> int:
        """Conjunction of any number of functions."""
        result = TRUE
        for f in fs:
            result = self.ite(result, f, FALSE)
        return result

    def or_(self, *fs: int) -> int:
        """Disjunction of any number of functions."""
        result = FALSE
        for f in fs:
            result = self.ite(result, TRUE, f)
        return result

    def xor(self, f: int, g: int) -> int:
        """Exclusive or."""
        return self.ite(f, self.not_(g), g)

    def iff(self, f: int, g: int) -> int:
        """Equivalence."""
        return self.ite(f, g, self.not_(g))

    def implies(self, f: int, g: int) -> int:
        """Implication ``f -> g``."""
        return self.ite(f, g, TRUE)

    # ------------------------------------------------- substitution and quantifiers
    def restrict(self, f: int, assignment: Mapping[int, bool]) -> int:
        """Fix some variables to constants."""
        memo: dict[int, int] = {}

        def walk(u: int) -> int:
            if u <= TRUE:
                return u
            if u not in memo:
                var = self._var[u]
                if var in assignment:
                    memo[u] = walk(self._high[u] if assignment[var] else self._low[u])
                else:
                    memo[u] = self.mk(var, walk(self._low[u]), walk(self._high[u]))
            return memo[u]

        return walk(f)

    def compose(self, f: int, substitution: Mapping[int, int]) -> int:
        """Simultaneously replace variables by functions."""
        memo: dict[int, int] = {}

        def walk(u: int) -> int:
            if u <= TRUE:
                return u
            if u not in memo:
                var = self._var[u]
                selector = substitution.get(var)
                if selector is None:
                    selector = self.var(var)
                memo[u] = self.ite(selector, walk(self._high[u]), walk(self._low[u]))
            return memo[u]

        return walk(f)

    def rename(self, f: int, mapping: Mapping[int, int]) -> int:
        """Rename variables according to ``mapping``."""
        return self.compose(f, {a: self.var(b) for a, b in mapping.items()})

    def exists(self, f: int, variables: Iterable[int]) -> int:
        """Existential quantification over ``variables``."""
        return self.and_exists(f, TRUE, variables)

    def forall(self, f: int, variables: Iterable[int]) -> int:
        """Universal quantification over ``variables``."""
        return self.not_(self.exists(self.not_(f), variables))

    def and_exists(self, f: int, g: int, variables: Iterable[int]) -> int:
        """Relational product ``exists V. f & g`` without building ``f & g``."""
        quantified = frozenset(variables)

        def walk(a: int, b: int) -> int:
            if a == FALSE or b == FALSE:
                return FALSE
            if a == TRUE and b == TRUE:
                return TRUE
            if a > b:
                a, b = b, a
            key = ("ae", a, b, quantified)
            result = self._cache.get(key)
            if result is None:
                var = self.var_at_level[min(self.level(a), self.level(b))]
                a0, a1 = self.cofactors(a, var)
                b0, b1 = self.cofactors(b, var)
                low = walk(a0, b0)
                if var in quantified:
                    # Early termination: TRUE absorbs the other branch.
                    result = TRUE if low == TRUE else self.or_(low, walk(a1, b1))
                else:
                    result = self.mk(var, low, walk(a1, b1))
                self._cache[key] = result
            return result

        return walk(f, g)

    # ---------------------------------------------------------------- queries
    def reachable_nodes(self, roots: Iterable[int]) -> set[int]:
        """Internal nodes reachable from any of ``roots``."""
        seen: set[int] = set()
        stack = [r for r in roots if r > TRUE]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            stack.extend(c for c in (self._low[u], self._high[u]) if c > TRUE)
        return seen

    def size(self, *roots: int) -> int:
        """Number of distinct internal nodes shared by ``roots``."""
        return len(self.reachable_nodes(roots))

    def live_nodes(self) -> int:
        """Number of internal nodes currently stored in the unique tables."""
        return sum(len(t) for t in self._unique)

    def support(self, f: int) -> set[int]:
        """Variables the function actually depends on."""
        return {self._var[u] for u in self.reachable_nodes([f])}

    def evaluate(self, f: int, assignment: Sequence[bool] | Mapping[int, bool]) -> bool:
        """Evaluate under a total assignment by following one path."""
        while f > TRUE:
            f = self._high[f] if assignment[self._var[f]] else self._low[f]
        return f == TRUE

    def count(self, f: int, variables: Iterable[int] | None = None) -> int:
        """Exact number of satisfying assignments over ``variables``.

        ``variables`` defaults to all declared variables and must contain the
        support of ``f``.
        """
        chosen = None if variables is None else set(variables)
        if chosen is not None and not self.support(f) <= chosen:
            raise ValueError("variables must cover the support of f")
        memo: dict[int, int] = {FALSE: 0, TRUE: 1}

        def walk(u: int) -> int:
            if u not in memo:
                lv = self.level(u)
                memo[u] = sum(
                    walk(c) << (self.level(c) - lv - 1)
                    for c in (self._low[u], self._high[u])
                )
            return memo[u]

        total = walk(f) << self.level(f)
        if chosen is not None:
            total >>= self.num_vars - len(chosen)
        return total

    def probability(self, f: int, p: Mapping[int, float]) -> float:
        """Probability that ``f`` holds when variable ``i`` is true w.p. ``p[i]``."""
        memo: dict[int, float] = {FALSE: 0.0, TRUE: 1.0}

        def walk(u: int) -> float:
            if u not in memo:
                q = p[self._var[u]]
                memo[u] = (1 - q) * walk(self._low[u]) + q * walk(self._high[u])
            return memo[u]

        return walk(f)

    def iter_sat(self, f: int, variables: Iterable[int]) -> Iterator[dict[int, bool]]:
        """Yield every satisfying assignment of ``variables``."""
        order = sorted(set(variables), key=self.level_of_var.__getitem__)
        if not self.support(f) <= set(order):
            raise ValueError("variables must cover the support of f")

        def walk(u: int, i: int, partial: dict[int, bool]) -> Iterator[dict[int, bool]]:
            if u == FALSE:
                return
            if i == len(order):
                yield dict(partial)
                return
            var = order[i]
            for value, child in zip((False, True), self.cofactors(u, var)):
                partial[var] = value
                yield from walk(child, i + 1, partial)
            del partial[var]

        yield from walk(f, 0, {})

    def pick(self, f: int, variables: Iterable[int]) -> dict[int, bool] | None:
        """Return one satisfying assignment, or ``None`` if unsatisfiable."""
        return next(self.iter_sat(f, variables), None)

    # ------------------------------------------------------------ maintenance
    def clear_cache(self) -> None:
        """Drop memoised operation results."""
        self._cache.clear()

    def collect_garbage(self, roots: Iterable[int]) -> int:
        """Free every node unreachable from ``roots``; return how many."""
        live = self.reachable_nodes(roots)
        freed = 0
        for table in self._unique:
            dead = [key for key, u in table.items() if u not in live]
            for key in dead:
                self._free.append(table.pop(key))
            freed += len(dead)
        self.clear_cache()
        return freed

    def check_invariants(self) -> None:
        """Assert that the store is reduced, ordered and consistent."""
        for var, table in enumerate(self._unique):
            for (low, high), u in table.items():
                assert low != high, "redundant node"
                assert (self._var[u], self._low[u], self._high[u]) == (var, low, high)
                for child in (low, high):
                    assert self.level(child) > self.level(u), "order violated"
                    if child > TRUE:
                        key = (self._low[child], self._high[child])
                        assert self._unique[self._var[child]].get(key) == child
