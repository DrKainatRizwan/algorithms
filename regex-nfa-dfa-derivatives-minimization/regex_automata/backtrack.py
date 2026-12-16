"""Naive backtracking matcher, kept to illustrate catastrophic blow-up.

Perl-style engines explore alternatives depth first.  Nested quantifiers such
as ``(a*)*b`` make the number of explored paths exponential in the input
length, whereas the automata engines stay linear.
"""
from __future__ import annotations

from . import ast


class StepLimitExceeded(RuntimeError):
    """Raised when the search exceeds its step budget."""


class Backtracker:
    """Continuation-passing matcher over the syntax tree."""

    def __init__(self, node: ast.Node, step_limit: int | None = None) -> None:
        if node.is_extended():
            raise ValueError("backtracking engine does not support & or ~")
        self.node = node
        self.step_limit = step_limit
        self.steps = 0

    def _tick(self) -> None:
        self.steps += 1
        if self.step_limit is not None and self.steps > self.step_limit:
            raise StepLimitExceeded(f"more than {self.step_limit} steps")

    def _m(self, node: ast.Node, s: str, i: int, k) -> bool:
        self._tick()
        kind = node.kind
        if kind == ast.EPS_K:
            return k(i)
        if kind == ast.EMPTY_K:
            return False
        if kind == ast.CHARS_K:
            assert node.cs is not None
            return i < len(s) and s[i] in node.cs and k(i + 1)
        if kind == ast.CAT_K:
            return self._m(node.args[0], s, i,
                           lambda j: self._m(node.args[1], s, j, k))
        if kind == ast.ALT_K:
            return any(self._m(a, s, i, k) for a in node.args)
        if kind == ast.STAR_K:
            inner = node.args[0]

            def loop(j: int) -> bool:
                self._tick()
                # try one more iteration (requiring progress), then give up
                if self._m(inner, s, j, lambda m: m > j and loop(m)):
                    return True
                return k(j)

            return loop(i)
        raise ValueError(kind)  # pragma: no cover

    def fullmatch(self, text: str) -> bool:
        self.steps = 0
        return self._m(self.node, text, 0, lambda j: j == len(text))
