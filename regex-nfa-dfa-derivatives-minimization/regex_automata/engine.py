"""High-level compiled-pattern API tying the engines together."""
from __future__ import annotations

from . import ast
from .backtrack import Backtracker
from .derivatives import matches as deriv_matches, to_dfa as deriv_to_dfa
from .dfa import DFA
from .nfa import NFA, thompson
from .parser import parse

ENGINES = ("dfa", "nfa", "derivative", "backtrack")


class Regex:
    """A compiled pattern with whole-string and leftmost-longest search.

    ``engine`` selects the matcher used by :meth:`fullmatch`; searching always
    runs on the minimal DFA.  Patterns using ``&`` or ``~`` are compiled via
    derivatives regardless of the requested automaton engine.
    """

    def __init__(self, pattern: str, engine: str = "dfa") -> None:
        if engine not in ENGINES:
            raise ValueError(f"unknown engine {engine!r}")
        self.pattern = pattern
        self.engine = engine
        self.node = parse(pattern)
        self._nfa: NFA | None = None
        self._dfa: DFA | None = None

    @property
    def nfa(self) -> NFA:
        if self._nfa is None:
            self._nfa = thompson(self.node)
        return self._nfa

    @property
    def dfa(self) -> DFA:
        """Minimal DFA for the language."""
        if self._dfa is None:
            if self.node.is_extended():
                raw = deriv_to_dfa(self.node)
            else:
                raw = self.nfa.to_dfa()
            self._dfa = raw.minimize()
        return self._dfa

    def fullmatch(self, text: str) -> bool:
        if self.engine == "nfa" and not self.node.is_extended():
            return self.nfa.accepts(text)
        if self.engine == "derivative":
            return deriv_matches(self.node, text)
        if self.engine == "backtrack":
            return Backtracker(self.node).fullmatch(text)
        return self.dfa.accepts(text)

    def _longest_from(self, text: str, start: int, live: set[int]) -> int:
        d = self.dfa
        q = d.start
        best = start if q in d.accepting else -1
        classify = d.alphabet.classify
        for j in range(start, len(text)):
            q = d.trans[q][classify(text[j])]
            if q not in live:
                break
            if q in d.accepting:
                best = j + 1
        return best

    def search(self, text: str, pos: int = 0) -> tuple[int, int] | None:
        """Leftmost-longest match as ``(start, end)``, or ``None``."""
        live = self.dfa.live_states()
        for i in range(pos, len(text) + 1):
            if self.dfa.start not in live:
                return None
            end = self._longest_from(text, i, live)
            if end >= 0:
                return (i, end)
        return None

    def findall(self, text: str) -> list[str]:
        """Non-overlapping leftmost-longest matches (empty matches skipped)."""
        out: list[str] = []
        pos = 0
        while pos <= len(text):
            m = self.search(text, pos)
            if m is None:
                break
            s, e = m
            if e == s:
                pos = s + 1
                continue
            out.append(text[s:e])
            pos = e
        return out

    def equivalent(self, other: "Regex") -> bool:
        return self.dfa.equivalent(other.dfa)

    def __repr__(self) -> str:
        return f"Regex({self.pattern!r}, engine={self.engine!r})"


def compile(pattern: str, engine: str = "dfa") -> Regex:  # noqa: A001
    return Regex(pattern, engine)


def language_size(pattern: str, length: int) -> int:
    """Number of strings of exactly ``length`` characters in the language."""
    return Regex(pattern).dfa.count_words(length)


def node_of(pattern: str) -> ast.Node:
    return parse(pattern)
