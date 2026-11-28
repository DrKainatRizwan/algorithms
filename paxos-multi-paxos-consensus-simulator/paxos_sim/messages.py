"""Message types exchanged by the Paxos nodes.

A *ballot* is a ``(round, node_id)`` pair; tuples compare lexicographically so
ballots issued by different nodes are totally ordered and never collide.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Ballot = tuple[int, int]
Command = tuple[str, str, int]  # (command id, key, value)

NO_BALLOT: Ballot = (0, -1)
NOOP: Command = ("__noop__", "", 0)


@dataclass(frozen=True)
class Prepare:
    ballot: Ballot


@dataclass(frozen=True)
class Promise:
    ballot: Ballot
    # single decree: (accepted_ballot, value) or None
    # multi paxos: {slot: (accepted_ballot, command)}
    accepted: Any


@dataclass(frozen=True)
class Accept:
    ballot: Ballot
    slot: int
    value: Any


@dataclass(frozen=True)
class Accepted:
    ballot: Ballot
    slot: int


@dataclass(frozen=True)
class Nack:
    ballot: Ballot
    promised: Ballot


@dataclass(frozen=True)
class Learn:
    slot: int
    value: Any


@dataclass(frozen=True)
class Heartbeat:
    ballot: Ballot
    commit: int = 0  # number of contiguous chosen slots known to the leader


@dataclass(frozen=True)
class CatchUp:
    from_slot: int


@dataclass(frozen=True)
class ClientRequest:
    command: Command


@dataclass(frozen=True)
class Timeout:
    kind: str
    token: int = 0
