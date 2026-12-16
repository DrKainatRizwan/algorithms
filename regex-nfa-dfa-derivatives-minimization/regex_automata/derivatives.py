"""Brzozowski derivatives: matching and DFA construction without an NFA.

The derivative ``D_c(r)`` denotes ``{w : c w in L(r)}``.  A string matches iff
repeatedly differentiating ends in a nullable expression.  Because the smart
constructors in :mod:`regex_automata.ast` normalise modulo ACI, only finitely
many derivatives exist and they form a DFA; intersection and complement come
for free.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache

from . import ast
from .charset import Alphabet
from .dfa import DFA


@lru_cache(maxsize=None)
def derive(node: ast.Node, code: int) -> ast.Node:
    """Derivative of ``node`` with respect to the code point ``code``."""
    k = node.kind
    if k in (ast.EMPTY_K, ast.EPS_K):
        return ast.EMPTY
    if k == ast.CHARS_K:
        assert node.cs is not None
        return ast.EPS if node.cs.contains_code(code) else ast.EMPTY
    if k == ast.CAT_K:
        a, b = node.args
        head = ast.cat(derive(a, code), b)
        return ast.alt(head, derive(b, code)) if a.nullable else head
    if k == ast.ALT_K:
        return ast.alt(*(derive(a, code) for a in node.args))
    if k == ast.STAR_K:
        return ast.cat(derive(node.args[0], code), node)
    if k == ast.AND_K:
        return ast.inter(*(derive(a, code) for a in node.args))
    if k == ast.NOT_K:
        return ast.neg(derive(node.args[0], code))
    raise ValueError(k)  # pragma: no cover


def matches(node: ast.Node, text: str) -> bool:
    """Anchored match by successive differentiation (no precompilation)."""
    for ch in text:
        node = derive(node, ord(ch))
        if node.kind == ast.EMPTY_K:
            return False
    return node.nullable


def to_dfa(node: ast.Node, max_states: int = 100_000) -> DFA:
    """Build the derivative automaton over the expression's own alphabet."""
    alpha = Alphabet(node.charsets())
    index = {node: 0}
    order = [node]
    rows: list[list[int]] = []
    i = 0
    while i < len(order):
        cur = order[i]
        row = []
        for rep in alpha.reps:
            nxt = derive(cur, rep)
            if nxt not in index:
                if len(order) >= max_states:
                    raise RuntimeError("derivative automaton exceeded max_states")
                index[nxt] = len(order)
                order.append(nxt)
            row.append(index[nxt])
        rows.append(row)
        i += 1
    return DFA(alpha, rows, 0, {j for j, r in enumerate(order) if r.nullable})


def derivative_chain(node: ast.Node, text: str) -> list[ast.Node]:
    """The sequence of derivatives visited while reading ``text`` (for display)."""
    out = [node]
    for ch in text:
        node = derive(node, ord(ch))
        out.append(node)
    return out
