"""Tree decompositions: elimination orderings, exact treewidth, nice form."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .graph import Graph


@dataclass(frozen=True)
class Node:
    """A node of a nice decomposition; ``vertex`` is set for introduce/forget."""

    kind: str  # "leaf" | "introduce" | "forget" | "join"
    bag: tuple[int, ...]
    vertex: int | None = None
    children: tuple[int, ...] = ()


@dataclass
class NiceDecomposition:
    """Nodes listed children-first; the last node is the root (empty bag)."""

    nodes: list[Node]

    @property
    def width(self) -> int:
        return max(len(node.bag) for node in self.nodes) - 1


def heuristic_order(g: Graph, strategy: str = "min_fill") -> list[int]:
    """Greedy elimination ordering using ``"min_degree"`` or ``"min_fill"``."""
    if strategy not in ("min_degree", "min_fill"):
        raise ValueError(f"unknown strategy {strategy!r}")
    work = g.copy()
    order: list[int] = []

    def fill_in(v: int) -> int:
        ns = work.adj[v]
        return sum(len(ns - work.adj[u]) - 1 for u in ns) // 2

    while work.adj:
        if strategy == "min_degree":
            v = min(work.adj, key=lambda x: (len(work.adj[x]), x))
        else:
            v = min(work.adj, key=lambda x: (fill_in(x), len(work.adj[x]), x))
        _eliminate(work, v)
        order.append(v)
    return order


def _eliminate(work: Graph, v: int) -> set[int]:
    """Turn N(v) into a clique, delete v and return the old neighbourhood."""
    ns = set(work.adj[v])
    for u in ns:
        work.adj[u] |= ns - {u}
    work.remove_vertex(v)
    return ns


def exact_treewidth(g: Graph) -> tuple[int, list[int]]:
    """Optimal width and ordering by the O*(2^n) subset dynamic programme."""
    order = g.vertices
    n = len(order)
    if n > 18:
        raise ValueError("exact treewidth is limited to 18 vertices")
    index = {v: i for i, v in enumerate(order)}
    nbr = [sum(1 << index[u] for u in g.adj[v]) for v in order]

    def degree_after(eliminated: int, v: int) -> int:
        """Vertices outside reachable from v through eliminated ones."""
        inside, frontier, reach = 0, nbr[v], nbr[v]
        while frontier := reach & eliminated & ~inside:
            inside |= frontier
            while frontier:
                low = frontier & -frontier
                reach |= nbr[low.bit_length() - 1]
                frontier ^= low
        return bin(reach & ~eliminated & ~(1 << v)).count("1")

    @lru_cache(maxsize=None)
    def solve(done: int) -> tuple[int, int]:
        if not done:
            return -1, -1
        best = (n, -1)
        for v in range(n):
            if done >> v & 1:
                before = done ^ (1 << v)
                width = max(solve(before)[0], degree_after(before, v))
                if width < best[0]:
                    best = (width, v)
        return best

    mask = (1 << n) - 1
    width = solve(mask)[0]
    sequence: list[int] = []
    while mask:
        last = solve(mask)[1]
        sequence.append(order[last])
        mask ^= 1 << last
    return width, sequence[::-1]


def tree_decomposition(g: Graph, order: list[int]) -> tuple[dict[int, set[int]], dict[int, int | None]]:
    """Bags and parent links indexed by the eliminated vertex."""
    if sorted(order) != g.vertices:
        raise ValueError("order must list every vertex exactly once")
    position = {v: i for i, v in enumerate(order)}
    work = g.copy()
    bags: dict[int, set[int]] = {}
    parent: dict[int, int | None] = {}
    for v in order:
        ns = _eliminate(work, v)
        bags[v] = ns | {v}
        parent[v] = min(ns, key=position.__getitem__) if ns else None
    return bags, parent


def make_nice(g: Graph, order: list[int] | None = None) -> NiceDecomposition:
    """Convert an elimination ordering into a nice tree decomposition."""
    order = heuristic_order(g) if order is None else order
    bags, parent = tree_decomposition(g, order)
    nodes: list[Node] = []

    def add(node: Node) -> int:
        nodes.append(node)
        return len(nodes) - 1

    def morph(top: int, target: set[int]) -> int:
        """Forget then introduce vertices until the bag equals ``target``."""
        bag = set(nodes[top].bag)
        for v in sorted(bag - target):
            bag.remove(v)
            top = add(Node("forget", tuple(sorted(bag)), v, (top,)))
        for v in sorted(target - bag):
            bag.add(v)
            top = add(Node("introduce", tuple(sorted(bag)), v, (top,)))
        return top

    def join(tops: list[int]) -> int:
        if not tops:
            return add(Node("leaf", ()))
        top = tops[0]
        for other in tops[1:]:
            top = add(Node("join", nodes[top].bag, None, (top, other)))
        return top

    pending: dict[int | None, list[int]] = {}
    for v in order:  # children are always eliminated before their parent
        children = [morph(t, bags[v]) for t in pending.pop(v, [])]
        top = join(children) if children else morph(join([]), bags[v])
        p = parent[v]
        if p is None:
            top = morph(top, set())
        pending.setdefault(p, []).append(top)
    join(pending.pop(None, []))
    return NiceDecomposition(nodes)
