"""Graph families and random generators (all seeded)."""
from __future__ import annotations

import itertools

import numpy as np

from .graph import Graph


def empty_graph(n: int) -> Graph:
    return Graph(n)


def complete_graph(n: int) -> Graph:
    return Graph(n, itertools.combinations(range(n), 2))


def path_graph(n: int) -> Graph:
    return Graph(n, [(i, i + 1) for i in range(n - 1)])


def cycle_graph(n: int) -> Graph:
    return Graph(n, [(i, (i + 1) % n) for i in range(n)])


def petersen_graph() -> Graph:
    outer = [(i, (i + 1) % 5) for i in range(5)]
    spokes = [(i, i + 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    return Graph(10, outer + spokes + inner)


def hypercube_graph(d: int) -> Graph:
    n = 1 << d
    return Graph(n, [(v, v ^ (1 << b)) for v in range(n) for b in range(d) if v < v ^ (1 << b)])


def rook_graph_4x4() -> Graph:
    """Line graph of K_{4,4}: SRG(16, 6, 2, 2)."""
    cells = [(r, c) for r in range(4) for c in range(4)]
    idx = {x: i for i, x in enumerate(cells)}
    edges = [(idx[a], idx[b]) for a, b in itertools.combinations(cells, 2)
             if (a[0] == b[0]) != (a[1] == b[1])]
    return Graph(16, edges)


def shrikhande_graph() -> Graph:
    """Cayley graph of Z4 x Z4 with connection set {+-(1,0), +-(0,1), +-(1,1)}: SRG(16, 6, 2, 2)."""
    conn = [(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)]
    idx = lambda a, b: 4 * (a % 4) + (b % 4)  # noqa: E731
    edges = {tuple(sorted((idx(a, b), idx(a + da, b + db))))
             for a in range(4) for b in range(4) for da, db in conn}
    return Graph(16, edges)


def random_gnp(n: int, p: float, seed: int = 0) -> Graph:
    rng = np.random.default_rng(seed)
    return Graph(n, [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p])


def random_regular(n: int, d: int, seed: int = 0, max_tries: int = 2000) -> Graph:
    """Random d-regular graph via the pairing model with rejection."""
    if n * d % 2 or d >= n:
        raise ValueError("need n*d even and d < n")
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        stubs = np.repeat(np.arange(n), d)
        rng.shuffle(stubs)
        pairs = stubs.reshape(-1, 2)
        seen = set()
        ok = True
        for a, b in pairs:
            key = (min(a, b), max(a, b))
            if a == b or key in seen:
                ok = False
                break
            seen.add(key)
        if ok:
            return Graph(n, [(int(a), int(b)) for a, b in seen])
    raise RuntimeError("failed to sample a simple regular graph")


def random_permutation(n: int, seed: int = 0) -> list[int]:
    return [int(x) for x in np.random.default_rng(seed).permutation(n)]


def disjoint_union(a: Graph, b: Graph) -> Graph:
    return Graph(a.n + b.n, a.edges() + [(u + a.n, v + a.n) for u, v in b.edges()])


def complement(g: Graph) -> Graph:
    return Graph(g.n, [(u, v) for u, v in itertools.combinations(range(g.n), 2) if not g.has_edge(u, v)])
