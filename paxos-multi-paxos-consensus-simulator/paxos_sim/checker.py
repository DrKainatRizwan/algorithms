"""Safety checking for Paxos executions.

The :class:`Ledger` records every acceptance event.  A value is *chosen* in a
slot when a majority of acceptors accepted it under the same ballot; safety
demands that at most one value is ever chosen per slot, regardless of what
the learners were told.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from .messages import NOOP, Ballot


class Ledger:
    def __init__(self, n: int) -> None:
        self.n = n
        self.quorum = n // 2 + 1
        # (slot, ballot) -> {acceptor: value}
        self._accepts: dict[tuple[int, Ballot], dict[int, Any]] = defaultdict(dict)
        self.decisions: list[tuple[int, int, Any]] = []  # (node, slot, value)

    def record_accept(self, node: int, slot: int, ballot: Ballot, value: Any) -> None:
        self._accepts[(slot, ballot)][node] = value

    def record_decide(self, node: int, slot: int, value: Any) -> None:
        self.decisions.append((node, slot, value))

    def chosen(self) -> dict[int, set[Any]]:
        """Map slot -> set of values chosen by some ballot's majority."""
        out: dict[int, set[Any]] = defaultdict(set)
        for (slot, _ballot), votes in self._accepts.items():
            counts: dict[Any, int] = defaultdict(int)
            for v in votes.values():
                counts[v] += 1
            for v, c in counts.items():
                if c >= self.quorum:
                    out[slot].add(v)
        return dict(out)

    def violations(self) -> list[str]:
        """Return human-readable descriptions of any safety violations."""
        problems: list[str] = []
        chosen = self.chosen()
        for slot, vals in sorted(chosen.items()):
            if len(vals) > 1:
                problems.append(f"slot {slot}: multiple values chosen {sorted(map(str, vals))}")
        first: dict[int, Any] = {}
        for node, slot, value in self.decisions:
            if slot in first and first[slot] != value:
                problems.append(f"slot {slot}: node {node} decided {value!r} but another decided {first[slot]!r}")
            first.setdefault(slot, value)
            if slot in chosen and value not in chosen[slot]:
                problems.append(f"slot {slot}: node {node} decided {value!r} which was never chosen")
        return problems


def check_logs(replicas: Iterable[Any], submitted: Iterable[str]) -> list[str]:
    """Check agreement, validity and exactly-once application on replicas."""
    reps = list(replicas)
    allowed = set(submitted)
    problems: list[str] = []
    slots: dict[int, Any] = {}
    for r in reps:
        for slot, cmd in r.chosen.items():
            if slot in slots and slots[slot] != cmd:
                problems.append(f"replica {r.node_id} disagrees at slot {slot}")
            slots.setdefault(slot, cmd)
            if cmd != NOOP and cmd[0] not in allowed:
                problems.append(f"slot {slot} holds unsubmitted command {cmd[0]}")
    for r in reps:
        ids = [c[0] for c in r.applied_log]
        if len(ids) != len(set(ids)):
            problems.append(f"replica {r.node_id} applied a command twice")
    logs = sorted((r.applied_log for r in reps), key=len)
    for short, long_ in zip(logs, logs[1:]):
        if long_[:len(short)] != short:
            problems.append("applied logs are not prefixes of one another")
    return problems
