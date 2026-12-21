"""VF2-style backtracking for graph and induced-subgraph isomorphism."""
from __future__ import annotations

from typing import Iterator

from .graph import Graph


class VF2Matcher:
    """Match ``pattern`` into ``target``.

    mode ``"iso"``: bijective isomorphism. mode ``"induced"``: pattern is
    isomorphic to an induced subgraph of target. Mappings go pattern -> target.
    Candidate pairs are drawn from the terminal sets and pruned by adjacency
    consistency plus look-ahead counts, following Cordella et al. (2004).
    """

    def __init__(self, target: Graph, pattern: Graph, mode: str = "iso") -> None:
        if mode not in ("iso", "induced"):
            raise ValueError("mode must be 'iso' or 'induced'")
        self.t, self.p, self.mode = target, pattern, mode
        self.core_p: dict[int, int] = {}
        self.core_t: dict[int, int] = {}
        self.calls = 0

    def _terminal(self, g: Graph, core: dict[int, int]) -> set[int]:
        out: set[int] = set()
        for v in core:
            out |= g.adj[v]
        return {v for v in out if v not in core}

    def _feasible(self, n: int, m: int, tt: set[int], tp: set[int]) -> bool:
        t, p = self.t, self.p
        iso = self.mode == "iso"
        if iso and t.degree(n) != p.degree(m):
            return False
        if t.degree(n) < p.degree(m):
            return False
        for q in p.adj[m]:
            if q in self.core_p and self.core_p[q] not in t.adj[n]:
                return False
        for r in t.adj[n]:
            if r in self.core_t and self.core_t[r] not in p.adj[m]:
                return False
        nt_t = sum(1 for r in t.adj[n] if r in tt)
        np_t = sum(1 for q in p.adj[m] if q in tp)
        new_t = sum(1 for r in t.adj[n] if r not in tt and r not in self.core_t)
        new_p = sum(1 for q in p.adj[m] if q not in tp and q not in self.core_p)
        if iso:
            return nt_t == np_t and new_t == new_p
        return nt_t >= np_t and new_t >= new_p

    def matches(self) -> Iterator[dict[int, int]]:
        if self.mode == "iso" and (self.t.n != self.p.n or self.t.m != self.p.m):
            return
        if self.t.n < self.p.n:
            return
        if self.mode == "iso" and self.t.degree_sequence() != self.p.degree_sequence():
            return
        yield from self._search()

    def _search(self) -> Iterator[dict[int, int]]:
        self.calls += 1
        if len(self.core_p) == self.p.n:
            yield dict(self.core_p)
            return
        tt = self._terminal(self.t, self.core_t)
        tp = self._terminal(self.p, self.core_p)
        if tp:
            m = min(tp)
            cands = sorted(tt)
        else:
            m = min(v for v in range(self.p.n) if v not in self.core_p)
            cands = [v for v in range(self.t.n) if v not in self.core_t]
        if tp and not tt:
            return
        for n in cands:
            if self._feasible(n, m, tt, tp):
                self.core_p[m], self.core_t[n] = n, m
                yield from self._search()
                del self.core_p[m], self.core_t[n]


def find_isomorphism(a: Graph, b: Graph) -> list[int] | None:
    """Return a mapping ``a -> b`` as a list, or ``None``."""
    for mp in VF2Matcher(b, a, "iso").matches():
        return [mp[v] for v in range(a.n)]
    return None


def count_isomorphisms(a: Graph, b: Graph, limit: int | None = None) -> int:
    """Number of isomorphisms a -> b (``|Aut|`` when ``a == b``), optionally capped."""
    c = 0
    for _ in VF2Matcher(b, a, "iso").matches():
        c += 1
        if limit is not None and c >= limit:
            break
    return c


def find_induced_subgraph(target: Graph, pattern: Graph) -> dict[int, int] | None:
    """Find an induced copy of ``pattern`` inside ``target`` (pattern vertex -> target vertex)."""
    for mp in VF2Matcher(target, pattern, "induced").matches():
        return mp
    return None
