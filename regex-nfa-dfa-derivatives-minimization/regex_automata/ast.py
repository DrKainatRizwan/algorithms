"""Regular-expression syntax trees with similarity-normalising constructors.

Nodes are hash-consed by a structural ``key`` string.  The smart constructors
(:func:`cat`, :func:`alt`, :func:`star`, :func:`inter`, :func:`neg`) apply the
associativity/commutativity/idempotence identities that guarantee a finite
number of distinct Brzozowski derivatives (Brzozowski 1964, Owens et al. 2009).
"""
from __future__ import annotations

from typing import Iterator

from .charset import CharSet

EMPTY_K, EPS_K, CHARS_K, CAT_K, ALT_K, STAR_K, AND_K, NOT_K = (
    "empty", "eps", "chars", "cat", "alt", "star", "and", "not")


class Node:
    """Immutable regex AST node."""

    __slots__ = ("kind", "args", "cs", "key", "nullable", "_hash")

    def __init__(self, kind: str, args: tuple["Node", ...] = (),
                 cs: CharSet | None = None) -> None:
        self.kind = kind
        self.args = args
        self.cs = cs
        if kind == EMPTY_K:
            self.key, self.nullable = "@0", False
        elif kind == EPS_K:
            self.key, self.nullable = "@e", True
        elif kind == CHARS_K:
            assert cs is not None
            self.key, self.nullable = cs.render(), False
        elif kind == CAT_K:
            self.key = "(" + args[0].key + args[1].key + ")"
            self.nullable = args[0].nullable and args[1].nullable
        elif kind == ALT_K:
            self.key = "(" + "|".join(a.key for a in args) + ")"
            self.nullable = any(a.nullable for a in args)
        elif kind == STAR_K:
            self.key, self.nullable = "(" + args[0].key + ")*", True
        elif kind == AND_K:
            self.key = "(" + "&".join(a.key for a in args) + ")"
            self.nullable = all(a.nullable for a in args)
        elif kind == NOT_K:
            self.key, self.nullable = "~(" + args[0].key + ")", not args[0].nullable
        else:  # pragma: no cover
            raise ValueError(kind)
        self._hash = hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Node) and self.key == other.key

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return self.key

    def walk(self) -> Iterator["Node"]:
        yield self
        for a in self.args:
            yield from a.walk()

    def charsets(self) -> list[CharSet]:
        return [n.cs for n in self.walk() if n.kind == CHARS_K and n.cs is not None]

    def size(self) -> int:
        return sum(1 for _ in self.walk())

    def is_extended(self) -> bool:
        """True when the tree uses intersection or complement."""
        return any(n.kind in (AND_K, NOT_K) for n in self.walk())


EMPTY = Node(EMPTY_K)
EPS = Node(EPS_K)


def chars(cs: CharSet) -> Node:
    return EMPTY if cs.is_empty() else Node(CHARS_K, cs=cs)


def literal(ch: str) -> Node:
    return chars(CharSet.single(ch))


UNIVERSE = Node(NOT_K, (EMPTY,))


def cat(a: Node, b: Node) -> Node:
    if a is EMPTY or b is EMPTY or a.kind == EMPTY_K or b.kind == EMPTY_K:
        return EMPTY
    if a.kind == EPS_K:
        return b
    if b.kind == EPS_K:
        return a
    if a.kind == CAT_K:
        return cat(a.args[0], cat(a.args[1], b))
    return Node(CAT_K, (a, b))


def cat_all(parts: list[Node]) -> Node:
    out = EPS
    for p in reversed(parts):
        out = cat(p, out)
    return out


def alt(*items: Node) -> Node:
    flat: dict[str, Node] = {}
    merged = CharSet()
    for it in items:
        subs = it.args if it.kind == ALT_K else (it,)
        for s in subs:
            if s.kind == EMPTY_K:
                continue
            if s.kind == CHARS_K:
                assert s.cs is not None
                merged = merged.union(s.cs)
            else:
                flat[s.key] = s
    if not merged.is_empty():
        m = chars(merged)
        flat[m.key] = m
    if UNIVERSE.key in flat:
        return UNIVERSE
    if not flat:
        return EMPTY
    ordered = tuple(flat[k] for k in sorted(flat))
    return ordered[0] if len(ordered) == 1 else Node(ALT_K, ordered)


def star(a: Node) -> Node:
    if a.kind in (EMPTY_K, EPS_K):
        return EPS
    if a.kind == STAR_K:
        return a
    return Node(STAR_K, (a,))


def inter(*items: Node) -> Node:
    flat: dict[str, Node] = {}
    for it in items:
        for s in (it.args if it.kind == AND_K else (it,)):
            if s.kind == EMPTY_K:
                return EMPTY
            if s.key != UNIVERSE.key:
                flat[s.key] = s
    if not flat:
        return UNIVERSE
    ordered = tuple(flat[k] for k in sorted(flat))
    return ordered[0] if len(ordered) == 1 else Node(AND_K, ordered)


def neg(a: Node) -> Node:
    return a.args[0] if a.kind == NOT_K else Node(NOT_K, (a,))


def optional(a: Node) -> Node:
    return alt(EPS, a)


def plus(a: Node) -> Node:
    return cat(a, star(a))


def repeat(a: Node, lo: int, hi: int | None) -> Node:
    """``a{lo,hi}``; ``hi=None`` means unbounded."""
    if hi is not None and hi < lo:
        raise ValueError("invalid repetition bounds")
    head = cat_all([a] * lo)
    if hi is None:
        return cat(head, star(a))
    tail = EPS
    for _ in range(hi - lo):
        tail = optional(cat(a, tail))
    return cat(head, tail)
