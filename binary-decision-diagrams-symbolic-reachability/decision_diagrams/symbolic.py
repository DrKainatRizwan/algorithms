"""Symbolic reachability for finite transition systems (McMillan, 1993).

State sets are BDDs over *current* variables; the transition relation relates
them to *next* variables.  The two copies are interleaved in the order, which
keeps frame conditions ``x' <-> x`` linear in size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .manager import BDD, FALSE, TRUE

State = tuple[int, ...]


@dataclass
class Reachability:
    """Result of a breadth-first fixed-point computation."""

    states: int
    rings: list[int]

    @property
    def depth(self) -> int:
        """Longest shortest distance from an initial state."""
        return len(self.rings) - 1


class TransitionSystem:
    """Asynchronous system over bounded integer state variables.

    Parameters
    ----------
    domains:
        Number of values of each state variable.
    """

    def __init__(self, domains: Sequence[int]) -> None:
        self.domains = list(domains)
        self.bdd = BDD()
        self.current: list[list[int]] = []
        self.next: list[list[int]] = []
        for size in self.domains:
            cur, nxt = [], []
            for _ in range(max(1, (size - 1).bit_length())):
                cur.append(self.bdd.add_var())
                nxt.append(self.bdd.add_var())
            self.current.append(cur)
            self.next.append(nxt)
        self.init = FALSE
        self.transitions: list[int] = []
        self._cur_vars = [v for group in self.current for v in group]
        self._next_to_cur = {
            n: c for cs, ns in zip(self.current, self.next) for c, n in zip(cs, ns)
        }
        self._cur_to_next = {c: n for n, c in self._next_to_cur.items()}

    def equals(self, index: int, value: int, primed: bool = False) -> int:
        """Predicate ``x[index] == value`` on the current or next copy."""
        if not 0 <= value < self.domains[index]:
            raise ValueError("value outside the variable's domain")
        bits = (self.next if primed else self.current)[index]
        literals = [
            self.bdd.var(v) if value >> k & 1 else self.bdd.not_(self.bdd.var(v))
            for k, v in enumerate(bits)
        ]
        return self.bdd.and_(*reversed(literals))

    def state(self, values: State) -> int:
        """Predicate selecting exactly one state."""
        return self.bdd.and_(*[self.equals(i, v) for i, v in enumerate(values)])

    def add_rule(self, guard: int, updates: dict[int, int]) -> None:
        """Add a guarded command; variables not in ``updates`` keep their value."""
        bdd = self.bdd
        parts = [guard]
        for i, (cur, nxt) in enumerate(zip(self.current, self.next)):
            if i in updates:
                parts.append(self.equals(i, updates[i], primed=True))
            else:
                parts.extend(bdd.iff(bdd.var(c), bdd.var(n)) for c, n in zip(cur, nxt))
        self.transitions.append(bdd.and_(*parts))

    def image(self, states: int) -> int:
        """Successors of ``states`` (disjunctively partitioned relation)."""
        bdd = self.bdd
        out = FALSE
        for relation in self.transitions:
            out = bdd.or_(out, bdd.and_exists(states, relation, self._cur_vars))
        return bdd.rename(out, self._next_to_cur)

    def preimage(self, states: int) -> int:
        """Predecessors of ``states``."""
        bdd = self.bdd
        primed = bdd.rename(states, self._cur_to_next)
        next_vars = list(self._next_to_cur)
        out = FALSE
        for relation in self.transitions:
            out = bdd.or_(out, bdd.and_exists(primed, relation, next_vars))
        return out

    def count_states(self, states: int) -> int:
        """Number of states in a set."""
        return self.bdd.count(states, self._cur_vars)

    def reachable(self, stop_at: int = FALSE) -> Reachability:
        """Breadth-first exploration, stopping early once ``stop_at`` is hit."""
        bdd = self.bdd
        seen = frontier = self.init
        rings = [frontier]
        while bdd.and_(frontier, stop_at) == FALSE:
            frontier = bdd.and_(self.image(frontier), bdd.not_(seen))
            if frontier == FALSE:
                break
            seen = bdd.or_(seen, frontier)
            rings.append(frontier)
        return Reachability(self.count_states(seen), rings)

    def decode(self, assignment: dict[int, bool]) -> State:
        """Turn a current-variable assignment into integer values."""
        return tuple(
            sum(assignment[v] << k for k, v in enumerate(bits)) for bits in self.current
        )

    def counterexample(self, bad: int) -> list[State] | None:
        """Shortest trace from an initial state into ``bad``, or ``None`` if safe."""
        bdd = self.bdd
        rings = self.reachable(stop_at=bad).rings
        hit = bdd.and_(rings[-1], bad)
        if hit == FALSE:
            return None
        state = self.decode(bdd.pick(hit, self._cur_vars))
        trace = [state]
        for ring in reversed(rings[:-1]):
            previous = bdd.and_(self.preimage(self.state(state)), ring)
            state = self.decode(bdd.pick(previous, self._cur_vars))
            trace.append(state)
        return trace[::-1]

    def deadlocks(self) -> int:
        """In-domain states with no enabled rule."""
        valid = self._valid()
        return self.bdd.and_(valid, self.bdd.not_(self.preimage(valid)))

    def _valid(self) -> int:
        """Encodings that correspond to values inside every domain."""
        bdd = self.bdd
        out = TRUE
        for i, size in enumerate(self.domains):
            out = bdd.and_(out, bdd.or_(*[self.equals(i, v) for v in range(size)]))
        return out


Successors = Callable[[State], list[State]]


def mod_counter(modulus: int) -> TransitionSystem:
    """A counter cycling through ``0 .. modulus - 1``."""
    system = TransitionSystem([modulus])
    system.init = system.state((0,))
    for v in range(modulus):
        system.add_rule(system.equals(0, v), {0: (v + 1) % modulus})
    return system


def peterson(faulty: bool = False) -> TransitionSystem:
    """Peterson's two-process mutual exclusion.

    Variables are ``(pc0, pc1, turn)`` with program counter 0 idle, 1 flag
    raised, 2 waiting, 3 critical.  ``faulty`` makes each process give priority
    to itself instead of to its rival, which breaks mutual exclusion.
    """
    s = TransitionSystem([4, 4, 2])
    bdd = s.bdd
    s.init = s.state((0, 0, 0))
    for i in (0, 1):
        other = 1 - i
        s.add_rule(s.equals(i, 0), {i: 1})
        s.add_rule(s.equals(i, 1), {i: 2, 2: i if faulty else other})
        may_enter = bdd.or_(s.equals(other, 0), s.equals(2, i))
        s.add_rule(bdd.and_(s.equals(i, 2), may_enter), {i: 3})
        s.add_rule(s.equals(i, 3), {i: 0})
    return s


def dining_philosophers(n: int, left_handed_last: bool = False) -> TransitionSystem:
    """``n`` philosophers: 0 thinking, 1 holding the first fork, 2 eating.

    Philosopher ``i`` sits between forks ``i`` (left) and ``i + 1`` (right) and
    takes the left one first.  With ``left_handed_last`` the final philosopher
    takes the right one first, which removes the circular wait.
    """
    if n < 2:
        raise ValueError("need at least two philosophers")
    s = TransitionSystem([3] * n)
    bdd = s.bdd
    s.init = s.state((0,) * n)

    def takes_right_first(i: int) -> bool:
        return left_handed_last and i == n - 1

    def fork_free(fork: int, asker: int) -> int:
        """Predicate: the neighbour sharing ``fork`` with ``asker`` lacks it."""
        neighbour = (fork - 1) % n if asker == fork else fork
        uses_as_left = neighbour == fork
        first = uses_as_left != takes_right_first(neighbour)
        holding = s.equals(neighbour, 2)
        if first:
            holding = bdd.or_(holding, s.equals(neighbour, 1))
        return bdd.not_(holding)

    for i in range(n):
        left, right = i, (i + 1) % n
        first, second = (right, left) if takes_right_first(i) else (left, right)
        s.add_rule(bdd.and_(s.equals(i, 0), fork_free(first, i)), {i: 1})
        s.add_rule(bdd.and_(s.equals(i, 1), fork_free(second, i)), {i: 2})
        s.add_rule(s.equals(i, 2), {i: 0})
    return s
