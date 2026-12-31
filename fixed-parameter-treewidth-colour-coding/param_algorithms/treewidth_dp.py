"""Dynamic programming over nice tree decompositions.

Each routine walks the nodes children-first and keeps, per node, a table from
bag states to optimal values (plus back-pointers for reconstruction).
"""

from __future__ import annotations

from .decomposition import NiceDecomposition, make_nice
from .graph import Graph


def max_weight_independent_set(g: Graph, weights: dict[int, float] | None = None,
                               decomposition: NiceDecomposition | None = None
                               ) -> tuple[float, set[int]]:
    """Maximum weight independent set in O(2^w) states per node."""
    td = decomposition or make_nice(g)
    weights = weights or {v: 1 for v in g.adj}
    tables: list[dict[frozenset[int], tuple[float, tuple]]] = []
    for node in td.nodes:
        table: dict[frozenset[int], tuple[float, tuple]] = {}

        def offer(state: frozenset[int], value: float, back: tuple) -> None:
            if state not in table or value > table[state][0]:
                table[state] = (value, back)

        if node.kind == "leaf":
            offer(frozenset(), 0, ())
        elif node.kind == "join":
            left, right = (tables[c] for c in node.children)
            for state, (value, _) in left.items():
                if state in right:
                    overlap = sum(weights[v] for v in state)
                    offer(state, value + right[state][0] - overlap, (state, state))
        else:
            v = node.vertex
            for state, (value, _) in tables[node.children[0]].items():
                if node.kind == "forget":
                    offer(state - {v}, value, (state,))
                    continue
                offer(state, value, (state,))
                if not g.adj[v] & state:
                    offer(state | {v}, value + weights[v], (state,))
        tables.append(table)
    chosen: set[int] = set()
    stack = [(len(td.nodes) - 1, frozenset())]
    while stack:
        i, state = stack.pop()
        chosen |= state
        stack.extend(zip(td.nodes[i].children, tables[i][state][1]))
    return tables[-1][frozenset()][0], chosen


IN, DOMINATED, WAITING = 0, 1, 2


def min_weight_dominating_set(g: Graph, weights: dict[int, float] | None = None,
                              decomposition: NiceDecomposition | None = None
                              ) -> tuple[float, set[int]]:
    """Minimum weight dominating set with three states per bag vertex.

    A vertex is in the set, already dominated, or still waiting for a
    dominator.  Joins cost O(4^w) since domination may come from either side.
    Weights must be non-negative.
    """
    td = decomposition or make_nice(g)
    weights = weights or {v: 1 for v in g.adj}
    tables: list[dict[tuple[int, ...], tuple[float, tuple]]] = []
    for node in td.nodes:
        table: dict[tuple[int, ...], tuple[float, tuple]] = {}

        def offer(state: tuple[int, ...], value: float, back: tuple) -> None:
            if state not in table or value < table[state][0]:
                table[state] = (value, back)

        if node.kind == "leaf":
            offer((), 0, ())
        elif node.kind == "join":
            left, right = (tables[c] for c in node.children)
            groups: dict[tuple[bool, ...], list] = {}
            for state, (value, _) in right.items():
                groups.setdefault(tuple(s == IN for s in state), []).append((state, value))
            for a, (value, _) in left.items():
                overlap = sum(weights[v] for v, s in zip(node.bag, a) if s == IN)
                for b, other in groups.get(tuple(s == IN for s in a), []):
                    merged = tuple(map(min, a, b))
                    offer(merged, value + other - overlap, (a, b))
        elif node.kind == "forget":
            child = td.nodes[node.children[0]]
            at = child.bag.index(node.vertex)
            for state, (value, _) in tables[node.children[0]].items():
                if state[at] != WAITING:
                    offer(state[:at] + state[at + 1:], value, (state,))
        else:
            v = node.vertex
            at = node.bag.index(v)
            child_bag = td.nodes[node.children[0]].bag
            near = [u in g.adj[v] for u in child_bag]
            for state, (value, _) in tables[node.children[0]].items():
                # v joins the set and dominates its waiting bag neighbours.
                updated = [DOMINATED if adj and s == WAITING else s
                           for s, adj in zip(state, near)]
                updated.insert(at, IN)
                offer(tuple(updated), value + weights[v], (state,))
                covered = any(adj and s == IN for s, adj in zip(state, near))
                mine = DOMINATED if covered else WAITING
                offer(state[:at] + (mine,) + state[at:], value, (state,))
        tables.append(table)
    chosen: set[int] = set()
    stack: list[tuple[int, tuple[int, ...]]] = [(len(td.nodes) - 1, ())]
    while stack:
        i, state = stack.pop()
        chosen.update(v for v, s in zip(td.nodes[i].bag, state) if s == IN)
        stack.extend(zip(td.nodes[i].children, tables[i][state][1]))
    return tables[-1][()][0], chosen


def count_colourings(g: Graph, q: int,
                     decomposition: NiceDecomposition | None = None) -> int:
    """Number of proper ``q``-colourings (exact, arbitrary precision)."""
    if q < 1:
        raise ValueError("q must be positive")
    td = decomposition or make_nice(g)
    tables: list[dict[tuple[int, ...], int]] = []
    for node in td.nodes:
        table: dict[tuple[int, ...], int] = {}
        if node.kind == "leaf":
            table[()] = 1
        elif node.kind == "join":
            left, right = (tables[c] for c in node.children)
            table = {s: n * right[s] for s, n in left.items() if s in right}
        elif node.kind == "forget":
            at = td.nodes[node.children[0]].bag.index(node.vertex)
            for state, n in tables[node.children[0]].items():
                key = state[:at] + state[at + 1:]
                table[key] = table.get(key, 0) + n
        else:
            v = node.vertex
            at = node.bag.index(v)
            child_bag = td.nodes[node.children[0]].bag
            for state, n in tables[node.children[0]].items():
                used = {s for u, s in zip(child_bag, state) if u in g.adj[v]}
                for c in range(q):
                    if c not in used:
                        table[state[:at] + (c,) + state[at:]] = n
        tables.append(table)
    return tables[-1].get((), 0)
