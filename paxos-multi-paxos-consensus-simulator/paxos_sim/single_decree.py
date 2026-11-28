"""Single-decree (basic) Paxos: every node is proposer, acceptor and learner."""
from __future__ import annotations

import random
from typing import Any, Optional

from .checker import Ledger
from .messages import (NO_BALLOT, Accept, Accepted, Ballot, Learn, Nack,
                       Prepare, Promise, Timeout)
from .network import Network, Node


class SingleDecreeNode(Node):
    """One Paxos participant deciding a single value.

    ``safe=False`` builds a deliberately broken proposer that ignores values
    reported in promises; it exists so the checker can be shown to catch the
    resulting agreement violations.
    ``backoff`` is the maximum random delay before retrying after a Nack;
    ``backoff=0`` retries immediately, which allows dueling proposers.
    """

    def __init__(self, node_id: int, n: int, ledger: Ledger, seed: int = 0,
                 safe: bool = True, backoff: int = 12, timeout: int = 20) -> None:
        self.node_id = node_id
        self.n = n
        self.majority = n // 2 + 1
        self.ledger = ledger
        self.safe = safe
        self.backoff = backoff
        self.timeout = timeout
        self.rng = random.Random(seed * 1000 + node_id)
        # acceptor state (persistent)
        self.promised: Ballot = NO_BALLOT
        self.accepted: Optional[tuple[Ballot, Any]] = None
        # proposer state
        self.want: Any = None
        self.round = 0
        self.ballot: Ballot = NO_BALLOT
        self.phase = 0
        self.promises: dict[int, Optional[tuple[Ballot, Any]]] = {}
        self.acks: set[int] = set()
        self.proposed: Any = None
        self.token = 0
        self.attempts = 0
        # learner state
        self.decided: Any = None
        self.has_decided = False

    # -- proposer ------------------------------------------------------
    def propose(self, value: Any) -> None:
        self.want = value
        self._start_round()

    def _start_round(self) -> None:
        if self.has_decided or self.want is None:
            return
        self.round += 1
        self.attempts += 1
        self.ballot = (self.round, self.node_id)
        self.phase = 1
        self.promises = {}
        self.acks = set()
        self.token += 1
        self.net.broadcast(self.node_id, Prepare(self.ballot))
        self.net.set_timer(self.node_id, self.timeout + self.rng.randint(0, self.backoff),
                           "round", self.token)

    def _retry_later(self) -> None:
        self.phase = 0
        self.token += 1
        delay = self.rng.randint(0, self.backoff) if self.backoff else 0
        self.net.set_timer(self.node_id, delay, "round", self.token)

    # -- event dispatch ------------------------------------------------
    def on_message(self, src: int, msg: Any) -> None:
        if isinstance(msg, Prepare):
            self._on_prepare(src, msg)
        elif isinstance(msg, Promise):
            self._on_promise(src, msg)
        elif isinstance(msg, Accept):
            self._on_accept(src, msg)
        elif isinstance(msg, Accepted):
            self._on_accepted(src, msg)
        elif isinstance(msg, Nack):
            self._on_nack(msg)
        elif isinstance(msg, Learn):
            self._decide(msg.value)
        elif isinstance(msg, Timeout):
            if msg.kind == "gossip":
                self._gossip(msg.token)
            elif msg.token == self.token:
                self._start_round()

    # -- acceptor ------------------------------------------------------
    def _on_prepare(self, src: int, msg: Prepare) -> None:
        if self.has_decided:
            self.net.send(self.node_id, src, Learn(0, self.decided))
        if msg.ballot > self.promised:
            self.promised = msg.ballot
            self.net.send(self.node_id, src, Promise(msg.ballot, self.accepted))
        else:
            self.net.send(self.node_id, src, Nack(msg.ballot, self.promised))

    def _on_accept(self, src: int, msg: Accept) -> None:
        if msg.ballot >= self.promised:
            self.promised = msg.ballot
            self.accepted = (msg.ballot, msg.value)
            self.ledger.record_accept(self.node_id, 0, msg.ballot, msg.value)
            self.net.send(self.node_id, src, Accepted(msg.ballot, 0))
        else:
            self.net.send(self.node_id, src, Nack(msg.ballot, self.promised))

    # -- proposer replies ----------------------------------------------
    def _on_promise(self, src: int, msg: Promise) -> None:
        if self.phase != 1 or msg.ballot != self.ballot:
            return
        self.promises[src] = msg.accepted
        if len(self.promises) < self.majority:
            return
        value = self.want
        if self.safe:
            reported = [a for a in self.promises.values() if a is not None]
            if reported:
                value = max(reported, key=lambda a: a[0])[1]
        self.proposed = value
        self.phase = 2
        self.net.broadcast(self.node_id, Accept(self.ballot, 0, value))

    def _on_accepted(self, src: int, msg: Accepted) -> None:
        if self.phase != 2 or msg.ballot != self.ballot:
            return
        self.acks.add(src)
        if len(self.acks) >= self.majority:
            self.phase = 3
            self._gossip(8)

    def _gossip(self, remaining: int) -> None:
        """Re-announce the decision a few times so lossy links still converge."""
        self.net.broadcast(self.node_id, Learn(0, self.proposed))
        if remaining > 1:
            self.net.set_timer(self.node_id, self.timeout, "gossip", remaining - 1)

    def _on_nack(self, msg: Nack) -> None:
        if msg.ballot == self.ballot and self.phase in (1, 2):
            self.round = max(self.round, msg.promised[0])
            self._retry_later()

    def _decide(self, value: Any) -> None:
        if not self.has_decided:
            self.has_decided = True
            self.decided = value
            self.token += 1
        self.ledger.record_decide(self.node_id, 0, value)


class SingleDecreeCluster:
    """Convenience wrapper wiring ``n`` nodes onto one network."""

    def __init__(self, n: int = 5, seed: int = 0, drop: float = 0.0, dup: float = 0.0,
                 safe: bool = True, backoff: int = 12) -> None:
        self.net = Network(seed=seed, drop=drop, dup=dup)
        self.ledger = Ledger(n)
        self.nodes = [SingleDecreeNode(i, n, self.ledger, seed, safe, backoff) for i in range(n)]
        for node in self.nodes:
            self.net.register(node)
        self.net.start()

    def decided_values(self) -> set[Any]:
        return {nd.decided for nd in self.nodes if nd.has_decided}

    def run(self, until: int = 2000, need: int | None = None) -> bool:
        need = need if need is not None else len(self.nodes)
        live = [nd for nd in self.nodes if nd.node_id not in self.net.crashed]
        need = min(need, len(live))
        return self.net.run(until, lambda: sum(nd.has_decided for nd in live) >= need)
