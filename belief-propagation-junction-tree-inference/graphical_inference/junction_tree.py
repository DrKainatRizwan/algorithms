"""Junction-tree (clique-tree) exact inference with Shafer-Shenoy messages."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .elimination import elimination_order
from .factors import Factor, indicator, multiply_all, ones
from .model import DiscreteModel


def build_cliques(adj: Mapping[int, set[int]], order: Sequence[int]) -> list[frozenset[int]]:
    """Maximal cliques of the graph triangulated by eliminating in ``order``."""
    g = {v: set(n) for v, n in adj.items()}
    cands: list[frozenset[int]] = []
    for v in order:
        nb = g[v]
        cands.append(frozenset(nb | {v}))
        for a in nb:
            g[a].discard(v)
            g[a].update(nb - {a})
        del g[v]
    cands = sorted(set(cands), key=lambda c: (-len(c), sorted(c)))
    maximal: list[frozenset[int]] = []
    for c in cands:
        if not any(c < m or c == m for m in maximal):
            maximal.append(c)
    return maximal


def max_weight_spanning_tree(cliques: Sequence[frozenset[int]]) -> list[tuple[int, int]]:
    """Kruskal on the clique graph with weight ``|C_i & C_j|``.

    A maximum-weight spanning tree of the clique graph of a chordal graph
    satisfies the running intersection property. Disconnected components
    are joined through empty separators, giving a tree over all cliques.
    """
    n = len(cliques)
    edges = [(len(cliques[i] & cliques[j]), i, j) for i in range(n) for j in range(i + 1, n)]
    edges.sort(key=lambda e: (-e[0], e[1], e[2]))
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree: list[tuple[int, int]] = []
    for _, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            tree.append((i, j))
    return tree


def running_intersection_holds(cliques: Sequence[frozenset[int]], edges: Sequence[tuple[int, int]]) -> bool:
    """Check that, for each variable, the cliques containing it are connected."""
    adj: dict[int, list[int]] = {i: [] for i in range(len(cliques))}
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    variables = set().union(*cliques) if cliques else set()
    for v in variables:
        nodes = [i for i, c in enumerate(cliques) if v in c]
        seen = {nodes[0]}
        stack = [nodes[0]]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in seen and v in cliques[y]:
                    seen.add(y)
                    stack.append(y)
        if len(seen) != len(nodes):
            return False
    return True


class JunctionTree:
    """Exact inference by message passing on a clique tree.

    Build once per model; call :meth:`calibrate` (optionally with evidence
    and in sum or max mode), then read marginals, ``log Z`` or a MAP state.
    """

    def __init__(self, model: DiscreteModel, heuristic: str = "min_fill"):
        self.model = model
        order, self.width = elimination_order(model.neighbours(), heuristic)
        self.cliques = build_cliques(model.neighbours(), order)
        self.edges = max_weight_spanning_tree(self.cliques)
        self.nbrs: dict[int, list[int]] = {i: [] for i in range(len(self.cliques))}
        for i, j in self.edges:
            self.nbrs[i].append(j)
            self.nbrs[j].append(i)
        # assign every factor to one clique that covers its scope
        self.assign: dict[int, list[int]] = {i: [] for i in range(len(self.cliques))}
        for k, f in enumerate(model.factors):
            home = next((i for i, c in enumerate(self.cliques) if set(f.vars) <= c), None)
            if home is None:  # pragma: no cover - impossible for a valid triangulation
                raise RuntimeError("no clique covers factor scope")
            self.assign[home].append(k)
        self.messages: dict[tuple[int, int], Factor] = {}
        self.beliefs_: dict[int, Factor] = {}
        self.mode = "sum"
        self.evidence: dict[int, int] = {}

    @property
    def max_clique_size(self) -> int:
        return max((len(c) for c in self.cliques), default=0)

    @property
    def total_table_size(self) -> int:
        """Total number of entries across all clique tables (memory cost)."""
        return sum(int(np.prod([self.model.cards[v] for v in c])) for c in self.cliques)

    # ------------------------------------------------------------------
    def _potential(self, i: int, evidence: Mapping[int, int]) -> Factor:
        c = sorted(self.cliques[i])
        psi = ones(c, self.model.cards)
        for k in self.assign[i]:
            psi = psi.product(self.model.factors[k])
        for v, x in evidence.items():
            if v in self.cliques[i] and self._evidence_home[v] == i:
                psi = psi.product(indicator(v, self.model.cards[v], x))
        return psi

    def _combine(self, f: Factor, vs: Sequence[int]) -> Factor:
        if self.mode == "sum":
            return f.marginalize(vs)
        return f.maximize(vs)

    def calibrate(self, evidence: Mapping[int, int] | None = None, mode: str = "sum") -> None:
        """Two-pass (collect/distribute) message passing from clique 0."""
        if mode not in ("sum", "max"):
            raise ValueError("mode must be 'sum' or 'max'")
        self.mode = mode
        self.evidence = dict(evidence or {})
        self._evidence_home = {}
        for v in self.evidence:
            self._evidence_home[v] = next(i for i, c in enumerate(self.cliques) if v in c)
        pot = {i: self._potential(i, self.evidence) for i in range(len(self.cliques))}
        self.messages = {}
        n = len(self.cliques)
        # components: run from the smallest unvisited clique of each tree
        visited: set[int] = set()
        self.roots: list[int] = []
        for r in range(n):
            if r in visited:
                continue
            self.roots.append(r)
            visited.add(r)
            order = [(r, -1)]
            idx = 0
            while idx < len(order):
                x, p = order[idx]
                idx += 1
                for y in self.nbrs[x]:
                    if y != p:
                        visited.add(y)
                        order.append((y, x))
            for x, p in reversed(order):       # collect: leaves -> root
                if p >= 0:
                    self.messages[(x, p)] = self._message(pot, x, p)
            for x, p in order:                 # distribute: root -> leaves
                if p >= 0:
                    self.messages[(p, x)] = self._message(pot, p, x)
        self.beliefs_ = {}
        for i in range(n):
            b = pot[i]
            for j in self.nbrs[i]:
                b = b.product(self.messages[(j, i)])
            self.beliefs_[i] = b
        self._pot = pot

    def _message(self, pot: Mapping[int, Factor], i: int, j: int) -> Factor:
        f = pot[i]
        for k in self.nbrs[i]:
            if k != j:
                f = f.product(self.messages[(k, i)])
        sep = self.cliques[i] & self.cliques[j]
        m = self._combine(f, [v for v in f.vars if v not in sep])
        return m

    # ------------------------------------------------------------------
    def log_partition(self) -> float:
        """``log`` of the (evidence-restricted) partition function.

        Without evidence this is ``log Z``; with evidence it is
        ``log(Z * P(evidence))``.
        """
        if self.mode != "sum":
            raise ValueError("calibrate in sum mode first")
        total = 0.0
        for r in self.roots:
            total += np.log(self.beliefs_[r].total())
        return float(total)

    def evidence_probability(self) -> float:
        """``P(evidence)`` from the ratio of restricted and full partition functions."""
        if not self.evidence:
            return 1.0
        full = JunctionTree(self.model)
        full.calibrate()
        return float(np.exp(self.log_partition() - full.log_partition()))

    def marginal(self, query: Sequence[int]) -> Factor:
        """Normalised marginal of ``query``, which must lie inside one clique."""
        q = set(query)
        for i, c in enumerate(self.cliques):
            if q <= c:
                b = self.beliefs_[i]
                f = self._combine(b, [v for v in b.vars if v not in q])
                return f.normalize()
        raise ValueError("query variables are not contained in a single clique")

    def marginals(self) -> dict[int, np.ndarray]:
        """Single-variable marginals (sum mode) or max-marginals (max mode)."""
        out = {}
        for v in self.model.variables:
            out[v] = self.marginal([v]).table
        return out

    def calibration_error(self) -> float:
        """Largest relative disagreement between adjacent cliques on a separator."""
        worst = 0.0
        for i, j in self.edges:
            sep = self.cliques[i] & self.cliques[j]
            a = self._combine(self.beliefs_[i], [v for v in self.beliefs_[i].vars if v not in sep])
            b = self._combine(self.beliefs_[j], [v for v in self.beliefs_[j].vars if v not in sep])
            b_t = b.table.transpose([b.vars.index(v) for v in a.vars]) if a.vars else b.table
            scale = max(float(np.abs(a.table).max()), 1e-300)
            worst = max(worst, float(np.abs(a.table - b_t).max()) / scale)
        return worst

    def map_assignment(self) -> tuple[dict[int, int], float]:
        """MAP state and its unnormalised value; requires max-mode calibration.

        Decoding walks the tree from each root, fixing each clique's
        remaining variables by argmax of its belief conditioned on the
        variables already fixed, which is consistent for ties as well.
        """
        if self.mode != "max":
            raise ValueError("calibrate in max mode first")
        assignment: dict[int, int] = dict(self.evidence)
        value = 1.0
        for r in self.roots:
            value *= float(self.beliefs_[r].table.max())
            stack = [(r, -1)]
            while stack:
                x, p = stack.pop()
                b = self.beliefs_[x].reduce({v: assignment[v] for v in self.beliefs_[x].vars if v in assignment})
                if b.vars:
                    idx = np.unravel_index(int(np.argmax(b.table)), b.table.shape)
                    for v, k in zip(b.vars, idx):
                        assignment[v] = int(k)
                for y in self.nbrs[x]:
                    if y != p:
                        stack.append((y, x))
        # variables not in any clique do not exist; all variables are covered
        return assignment, value
