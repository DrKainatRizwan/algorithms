"""Thompson NFA construction, simulation and subset construction."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import ast
from .charset import Alphabet, CharSet
from .dfa import DFA


class UnsupportedOperator(ValueError):
    """Intersection/complement have no direct Thompson construction."""


@dataclass
class NFA:
    """Epsilon-NFA with a single start and a single accepting state."""

    eps: list[list[int]] = field(default_factory=list)
    edges: list[list[tuple[CharSet, int]]] = field(default_factory=list)
    start: int = 0
    accept: int = 0

    def new_state(self) -> int:
        self.eps.append([])
        self.edges.append([])
        return len(self.eps) - 1

    @property
    def n_states(self) -> int:
        return len(self.eps)

    def n_transitions(self) -> int:
        return sum(len(e) for e in self.eps) + sum(len(e) for e in self.edges)

    # simulation -----------------------------------------------------------
    def closure(self, states: set[int] | frozenset[int]) -> frozenset[int]:
        seen = set(states)
        stack = list(states)
        while stack:
            q = stack.pop()
            for t in self.eps[q]:
                if t not in seen:
                    seen.add(t)
                    stack.append(t)
        return frozenset(seen)

    def move(self, states: frozenset[int], code: int) -> set[int]:
        out: set[int] = set()
        for q in states:
            for cs, t in self.edges[q]:
                if cs.contains_code(code):
                    out.add(t)
        return out

    def accepts(self, text: str) -> bool:
        """Set-based simulation: O(|text| * |NFA|) time, O(|NFA|) space."""
        cur = self.closure({self.start})
        for ch in text:
            cur = self.closure(self.move(cur, ord(ch)))
            if not cur:
                return False
        return self.accept in cur

    # determinisation ------------------------------------------------------
    def alphabet(self) -> Alphabet:
        return Alphabet(cs for row in self.edges for cs, _ in row)

    def to_dfa(self) -> DFA:
        """Subset construction over the NFA's alphabet partition."""
        alpha = self.alphabet()
        init = self.closure({self.start})
        index = {init: 0}
        order = [init]
        rows: list[list[int]] = []
        i = 0
        while i < len(order):
            subset = order[i]
            row = []
            for rep in alpha.reps:
                nxt = self.closure(self.move(subset, rep))
                if nxt not in index:
                    index[nxt] = len(order)
                    order.append(nxt)
                row.append(index[nxt])
            rows.append(row)
            i += 1
        acc = {index[s] for s in order if self.accept in s}
        return DFA(alpha, rows, 0, acc)


def _build(nfa: NFA, node: ast.Node) -> tuple[int, int]:
    s, t = nfa.new_state(), nfa.new_state()
    k = node.kind
    if k == ast.EPS_K:
        nfa.eps[s].append(t)
    elif k == ast.EMPTY_K:
        pass
    elif k == ast.CHARS_K:
        assert node.cs is not None
        nfa.edges[s].append((node.cs, t))
    elif k == ast.CAT_K:
        a_s, a_t = _build(nfa, node.args[0])
        b_s, b_t = _build(nfa, node.args[1])
        nfa.eps[s].append(a_s)
        nfa.eps[a_t].append(b_s)
        nfa.eps[b_t].append(t)
    elif k == ast.ALT_K:
        for arg in node.args:
            a_s, a_t = _build(nfa, arg)
            nfa.eps[s].append(a_s)
            nfa.eps[a_t].append(t)
    elif k == ast.STAR_K:
        a_s, a_t = _build(nfa, node.args[0])
        nfa.eps[s] += [a_s, t]
        nfa.eps[a_t] += [a_s, t]
    else:
        raise UnsupportedOperator(
            "Thompson construction does not support & or ~; use the derivative engine")
    return s, t


def thompson(node: ast.Node) -> NFA:
    """Thompson's construction: at most 2 states per syntax-tree node."""
    nfa = NFA()
    nfa.start, nfa.accept = _build(nfa, node)
    return nfa
