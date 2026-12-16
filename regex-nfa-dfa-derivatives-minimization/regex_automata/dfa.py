"""Complete deterministic automata over a partitioned alphabet.

Provides Hopcroft and Moore minimisation, boolean closure operations,
equivalence checking with counterexamples, shortest-word extraction and exact
word counting by length.
"""
from __future__ import annotations

from collections import deque
from typing import Callable, Sequence

from .charset import Alphabet


class DFA:
    """Total DFA: ``trans[q][c]`` is defined for every state and class ``c``."""

    def __init__(self, alphabet: Alphabet, trans: Sequence[Sequence[int]],
                 start: int, accepting: set[int]) -> None:
        self.alphabet = alphabet
        self.trans: list[list[int]] = [list(r) for r in trans]
        self.start = start
        self.accepting = set(accepting)

    @property
    def n_states(self) -> int:
        return len(self.trans)

    # running ------------------------------------------------------------
    def step(self, q: int, ch: str) -> int:
        return self.trans[q][self.alphabet.classify(ch)]

    def accepts(self, text: str) -> bool:
        q = self.start
        classify = self.alphabet.classify
        for ch in text:
            q = self.trans[q][classify(ch)]
        return q in self.accepting

    # structure ------------------------------------------------------------
    def reachable(self) -> set[int]:
        seen = {self.start}
        todo = [self.start]
        while todo:
            q = todo.pop()
            for t in self.trans[q]:
                if t not in seen:
                    seen.add(t)
                    todo.append(t)
        return seen

    def live_states(self) -> set[int]:
        """States from which an accepting state is reachable."""
        rev: list[list[int]] = [[] for _ in self.trans]
        for q, row in enumerate(self.trans):
            for t in row:
                rev[t].append(q)
        live = set(self.accepting)
        todo = list(live)
        while todo:
            q = todo.pop()
            for p in rev[q]:
                if p not in live:
                    live.add(p)
                    todo.append(p)
        return live

    def trim(self) -> "DFA":
        """Drop unreachable states (keeps the automaton total)."""
        order = sorted(self.reachable())
        idx = {q: i for i, q in enumerate(order)}
        return DFA(self.alphabet, [[idx[t] for t in self.trans[q]] for q in order],
                   idx[self.start], {idx[q] for q in self.accepting if q in idx})

    # minimisation ---------------------------------------------------------
    def minimize(self) -> "DFA":
        """Hopcroft's O(k n log n) partition-refinement minimisation."""
        d = self.trim()
        n, k = d.n_states, len(d.alphabet)
        inv: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(k)]
        for q in range(n):
            for c in range(k):
                inv[c][d.trans[q][c]].append(q)
        final = set(d.accepting)
        rest = set(range(n)) - final
        blocks: list[set[int]] = [b for b in (final, rest) if b]
        block_of = [0] * n
        for i, b in enumerate(blocks):
            for q in b:
                block_of[q] = i
        work = {min(range(len(blocks)), key=lambda i: len(blocks[i]))} if len(blocks) > 1 else set()
        while work:
            a = work.pop()
            splitter = set(blocks[a])
            for c in range(k):
                x: set[int] = set()
                for q in splitter:
                    x.update(inv[c][q])
                hit: dict[int, set[int]] = {}
                for q in x:
                    hit.setdefault(block_of[q], set()).add(q)
                for bid, inside in hit.items():
                    block = blocks[bid]
                    if len(inside) == len(block):
                        continue
                    outside = block - inside
                    blocks[bid] = inside
                    new_id = len(blocks)
                    blocks.append(outside)
                    for q in outside:
                        block_of[q] = new_id
                    if bid in work:
                        work.add(new_id)
                    else:
                        work.add(bid if len(inside) <= len(outside) else new_id)
        return d._quotient(block_of, len(blocks))

    def minimize_moore(self) -> "DFA":
        """Moore's O(k n^2) refinement; used as an independent cross-check."""
        d = self.trim()
        cls = [1 if q in d.accepting else 0 for q in range(d.n_states)]
        count = len(set(cls))
        while True:
            sig: dict[tuple[int, ...], int] = {}
            new = []
            for q in range(d.n_states):
                key = (cls[q], *(cls[t] for t in d.trans[q]))
                new.append(sig.setdefault(key, len(sig)))
            if len(sig) == count:
                return d._quotient(new, len(sig))
            cls, count = new, len(sig)

    def _quotient(self, block_of: list[int], n_blocks: int) -> "DFA":
        trans: list[list[int]] = [[] for _ in range(n_blocks)]
        done = [False] * n_blocks
        for q, b in enumerate(block_of):
            if not done[b]:
                trans[b] = [block_of[t] for t in self.trans[q]]
                done[b] = True
        acc = {block_of[q] for q in self.accepting}
        return DFA(self.alphabet, trans, block_of[self.start], acc)._renumber()

    def _renumber(self) -> "DFA":
        """Canonical BFS numbering (class order), so minimal DFAs compare equal."""
        order = {self.start: 0}
        queue = deque([self.start])
        while queue:
            q = queue.popleft()
            for t in self.trans[q]:
                if t not in order:
                    order[t] = len(order)
                    queue.append(t)
        inv = sorted(order, key=order.__getitem__)
        return DFA(self.alphabet, [[order[t] for t in self.trans[q]] for q in inv],
                   0, {order[q] for q in self.accepting if q in order})

    # boolean operations -----------------------------------------------------
    def complement(self) -> "DFA":
        return DFA(self.alphabet, self.trans, self.start,
                   set(range(self.n_states)) - self.accepting)

    def _reclassify(self, new: Alphabet) -> "DFA":
        """Re-express over a finer alphabet."""
        m = [self.alphabet.classify_code(r) for r in new.reps]
        return DFA(new, [[row[c] for c in m] for row in self.trans], self.start, self.accepting)

    def product(self, other: "DFA", op: Callable[[bool, bool], bool]) -> "DFA":
        alpha = self.alphabet.refine(other.alphabet)
        a, b = self._reclassify(alpha), other._reclassify(alpha)
        index = {(a.start, b.start): 0}
        queue = deque([(a.start, b.start)])
        rows: list[list[int]] = []
        acc: set[int] = set()
        while queue:
            p, q = queue.popleft()
            me = index[(p, q)]
            while len(rows) <= me:
                rows.append([])
            if op(p in a.accepting, q in b.accepting):
                acc.add(me)
            row = []
            for c in range(len(alpha)):
                nxt = (a.trans[p][c], b.trans[q][c])
                if nxt not in index:
                    index[nxt] = len(index)
                    queue.append(nxt)
                row.append(index[nxt])
            rows[me] = row
        return DFA(alpha, rows, 0, acc)

    def intersection(self, other: "DFA") -> "DFA":
        return self.product(other, lambda x, y: x and y)

    def union(self, other: "DFA") -> "DFA":
        return self.product(other, lambda x, y: x or y)

    def difference(self, other: "DFA") -> "DFA":
        return self.product(other, lambda x, y: x and not y)

    def symmetric_difference(self, other: "DFA") -> "DFA":
        return self.product(other, lambda x, y: x != y)

    # decision procedures ------------------------------------------------------
    def shortest_accepted(self) -> str | None:
        """Shortest (then class-order-first) accepted word, or ``None``."""
        parent: dict[int, tuple[int, int] | None] = {self.start: None}
        queue = deque([self.start])
        while queue:
            q = queue.popleft()
            if q in self.accepting:
                chars: list[str] = []
                cur: int = q
                while parent[cur] is not None:
                    prev, c = parent[cur]  # type: ignore[misc]
                    chars.append(chr(self.alphabet.reps[c]))
                    cur = prev
                return "".join(reversed(chars))
            for c, t in enumerate(self.trans[q]):
                if t not in parent:
                    parent[t] = (q, c)
                    queue.append(t)
        return None

    def is_empty(self) -> bool:
        return self.shortest_accepted() is None

    def is_universal(self) -> bool:
        return self.complement().is_empty()

    def equivalent(self, other: "DFA") -> bool:
        return self.counterexample(other) is None

    def counterexample(self, other: "DFA") -> str | None:
        """Shortest word accepted by exactly one automaton."""
        return self.symmetric_difference(other).shortest_accepted()

    def is_subset_of(self, other: "DFA") -> bool:
        return self.difference(other).is_empty()

    def count_words(self, length: int) -> int:
        """Exact number of accepted words of ``length`` code points."""
        sizes = [self.alphabet.class_size(c) for c in range(len(self.alphabet))]
        vec = [0] * self.n_states
        vec[self.start] = 1
        for _ in range(length):
            nxt = [0] * self.n_states
            for q, w in enumerate(vec):
                if w:
                    for c, t in enumerate(self.trans[q]):
                        nxt[t] += w * sizes[c]
            vec = nxt
        return sum(vec[q] for q in self.accepting)

    def is_finite_language(self) -> bool:
        """True iff no cycle lies on a path from start to an accepting state."""
        useful = self.reachable() & self.live_states()
        color: dict[int, int] = {}

        def dfs(q: int) -> bool:
            color[q] = 1
            for t in self.trans[q]:
                if t not in useful:
                    continue
                if color.get(t) == 1 or (t not in color and dfs(t)):
                    return True
            color[q] = 2
            return False

        return not (self.start in useful and dfs(self.start))
