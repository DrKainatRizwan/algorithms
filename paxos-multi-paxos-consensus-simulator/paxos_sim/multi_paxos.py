"""Multi-Paxos replicated log with a stable leader and a key-value state machine."""
from __future__ import annotations

import random
from typing import Any, Optional

from .checker import Ledger
from .messages import (NO_BALLOT, NOOP, Accept, Accepted, Ballot, CatchUp, ClientRequest,
                       Command, Heartbeat, Learn, Nack, Prepare, Promise, Timeout)
from .network import Network, Node

FOLLOWER, CANDIDATE, LEADER = "follower", "candidate", "leader"


class Replica(Node):
    """A replica that is acceptor, learner and (when elected) leader.

    Phase 1 (Prepare/Promise) is run once per leadership term for *all* slots;
    afterwards each command costs a single Accept/Accepted round trip.
    Acceptor state (``promised``, ``accepted``, ``chosen``) survives crashes;
    all leader state is volatile.
    """

    def __init__(self, node_id: int, n: int, ledger: Ledger, seed: int = 0,
                 tick: int = 5, election_timeout: int = 25) -> None:
        self.node_id = node_id
        self.n = n
        self.majority = n // 2 + 1
        self.ledger = ledger
        self.tick = tick
        self.election_timeout = election_timeout
        self.rng = random.Random(seed * 7919 + node_id)
        # persistent
        self.promised: Ballot = NO_BALLOT
        self.accepted: dict[int, tuple[Ballot, Command]] = {}
        self.chosen: dict[int, Command] = {}
        # state machine
        self.applied = 0
        self.applied_log: list[Command] = []
        self.applied_ids: set[str] = set()
        self.store: dict[str, int] = {}
        # volatile
        self.pending: dict[str, Command] = {}
        self._reset_volatile()

    def _reset_volatile(self) -> None:
        self.role = FOLLOWER
        self.ballot: Ballot = NO_BALLOT
        self.promises: dict[int, dict[int, tuple[Ballot, Command]]] = {}
        self.proposals: dict[int, Command] = {}
        self.proposed_at: dict[int, int] = {}
        self.acks: dict[int, set[int]] = {}
        self.next_slot = 0
        self.leader_hint: Optional[int] = None
        self.last_heard = self.net.now if hasattr(self, "net") else 0
        self.campaign_at = 0
        self.timeout_now = self.election_timeout + self.rng.randint(0, self.election_timeout)
        self.terms_led = getattr(self, "terms_led", 0)

    # -- lifecycle -----------------------------------------------------
    def on_start(self) -> None:
        self.last_heard = self.net.now
        self.net.set_timer(self.node_id, self.tick + self.node_id, "tick")

    def on_recover(self) -> None:
        self._reset_volatile()
        self.last_heard = self.net.now
        self.net.set_timer(self.node_id, self.tick, "tick")

    @property
    def is_leader(self) -> bool:
        return self.role == LEADER

    # -- dispatch ------------------------------------------------------
    def on_message(self, src: int, msg: Any) -> None:
        if isinstance(msg, Timeout):
            if msg.kind == "tick":
                self._on_tick()
        elif isinstance(msg, ClientRequest):
            self._on_request(msg.command)
        elif isinstance(msg, Prepare):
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
            self._learn(msg.slot, msg.value)
        elif isinstance(msg, Heartbeat):
            self._on_heartbeat(src, msg)
        elif isinstance(msg, CatchUp):
            for slot in sorted(s for s in self.chosen if s >= msg.from_slot):
                self.net.send(self.node_id, src, Learn(slot, self.chosen[slot]))

    # -- timers --------------------------------------------------------
    def _on_tick(self) -> None:
        net, now = self.net, self.net.now
        net.set_timer(self.node_id, self.tick, "tick")
        if self.role == LEADER:
            net.broadcast(self.node_id, Heartbeat(self.ballot, self._contiguous()))
            for slot, cmd in sorted(self.proposals.items()):
                stale = now - self.proposed_at.get(slot, 0) >= 3 * self.tick
                if stale and len(self.acks.get(slot, ())) < self.n:
                    net.broadcast(self.node_id, Accept(self.ballot, slot, cmd))
            return
        if self.role == CANDIDATE:
            if now - self.campaign_at > self.timeout_now:
                self._campaign()
            return
        if not self.pending:
            return
        if now - self.last_heard > self.timeout_now:
            self._campaign()
        elif self.leader_hint not in (None, self.node_id):
            for cmd in list(self.pending.values()):
                net.send(self.node_id, self.leader_hint, ClientRequest(cmd))

    # -- client requests -----------------------------------------------
    def _on_request(self, cmd: Command) -> None:
        if cmd[0] in self.applied_ids:
            return
        self.pending[cmd[0]] = cmd
        if self.role == LEADER:
            self._propose(cmd)
        elif self.role == FOLLOWER:
            if (self.leader_hint not in (None, self.node_id)
                    and self.net.now - self.last_heard <= self.timeout_now):
                self.net.send(self.node_id, self.leader_hint, ClientRequest(cmd))
            elif self.net.now - self.last_heard > self.timeout_now:
                self._campaign()

    def _propose(self, cmd: Command) -> None:
        if any(c[0] == cmd[0] for c in self.proposals.values()):
            return
        slot = self.next_slot
        self.next_slot += 1
        self.proposals[slot] = cmd
        self.proposed_at[slot] = self.net.now
        self.acks[slot] = set()
        self.net.broadcast(self.node_id, Accept(self.ballot, slot, cmd))

    # -- phase 1 -------------------------------------------------------
    def _campaign(self) -> None:
        self.role = CANDIDATE
        self.ballot = (max(self.promised[0], self.ballot[0]) + 1, self.node_id)
        self.promises = {}
        self.campaign_at = self.net.now
        self.timeout_now = self.election_timeout + self.rng.randint(0, self.election_timeout)
        self.leader_hint = None
        self.net.broadcast(self.node_id, Prepare(self.ballot))

    def _step_down(self, higher: Ballot) -> None:
        if self.role != FOLLOWER and higher > self.ballot:
            self.role = FOLLOWER
            self.proposals, self.acks = {}, {}
            self.last_heard = self.net.now
            if self.leader_hint == self.node_id:
                self.leader_hint = None

    def _on_prepare(self, src: int, msg: Prepare) -> None:
        if msg.ballot > self.promised:
            self.promised = msg.ballot
            self._step_down(msg.ballot)
            self.last_heard = self.net.now
            self.net.send(self.node_id, src, Promise(msg.ballot, dict(self.accepted)))
        else:
            self.net.send(self.node_id, src, Nack(msg.ballot, self.promised))

    def _on_promise(self, src: int, msg: Promise) -> None:
        if self.role != CANDIDATE or msg.ballot != self.ballot:
            return
        self.promises[src] = msg.accepted
        if len(self.promises) < self.majority:
            return
        # Adopt, for each slot, the value accepted under the highest ballot.
        best: dict[int, tuple[Ballot, Command]] = {}
        for acc in self.promises.values():
            for slot, (b, v) in acc.items():
                if slot not in best or b > best[slot][0]:
                    best[slot] = (b, v)
        top = max(list(best) + list(self.chosen) + [-1])
        self.role = LEADER
        self.terms_led += 1
        self.leader_hint = self.node_id
        self.proposals, self.acks = {}, {}
        for slot in range(top + 1):
            if slot in self.chosen:
                cmd = self.chosen[slot]
            elif slot in best:
                cmd = best[slot][1]
            else:
                cmd = NOOP  # fill the gap so later slots can be applied
            self.proposals[slot] = cmd
            self.proposed_at[slot] = self.net.now
            self.acks[slot] = set()
            self.net.broadcast(self.node_id, Accept(self.ballot, slot, cmd))
        self.next_slot = top + 1
        for cmd in list(self.pending.values()):
            if cmd[0] not in self.applied_ids:
                self._propose(cmd)

    def _on_nack(self, msg: Nack) -> None:
        if msg.ballot == self.ballot and self.role != FOLLOWER:
            self.role = FOLLOWER
            self.proposals, self.acks = {}, {}
            self.ballot = (max(self.ballot[0], msg.promised[0]), self.node_id)
            self.last_heard = self.net.now
            if self.leader_hint == self.node_id:
                self.leader_hint = None

    # -- phase 2 -------------------------------------------------------
    def _on_accept(self, src: int, msg: Accept) -> None:
        if msg.ballot >= self.promised:
            self.promised = msg.ballot
            self._step_down(msg.ballot)
            self.accepted[msg.slot] = (msg.ballot, msg.value)
            self.ledger.record_accept(self.node_id, msg.slot, msg.ballot, msg.value)
            self.leader_hint = src
            self.last_heard = self.net.now
            self.net.send(self.node_id, src, Accepted(msg.ballot, msg.slot))
        else:
            self.net.send(self.node_id, src, Nack(msg.ballot, self.promised))

    def _on_accepted(self, src: int, msg: Accepted) -> None:
        if self.role != LEADER or msg.ballot != self.ballot or msg.slot not in self.proposals:
            return
        self.acks[msg.slot].add(src)
        if msg.slot in self.chosen:
            self.net.send(self.node_id, src, Learn(msg.slot, self.chosen[msg.slot]))
        elif len(self.acks[msg.slot]) >= self.majority:
            cmd = self.proposals[msg.slot]
            self._learn(msg.slot, cmd)
            self.net.broadcast(self.node_id, Learn(msg.slot, cmd))

    def _on_heartbeat(self, src: int, msg: Heartbeat) -> None:
        if msg.ballot >= self.promised:
            self.leader_hint = src
            self.last_heard = self.net.now
            self._step_down(msg.ballot)
            if msg.commit > self.applied and src != self.node_id:
                self.net.send(self.node_id, src, CatchUp(self.applied))

    def _contiguous(self) -> int:
        n = 0
        while n in self.chosen:
            n += 1
        return n

    # -- learning and execution ----------------------------------------
    def _learn(self, slot: int, cmd: Command) -> None:
        self.ledger.record_decide(self.node_id, slot, cmd)
        if slot in self.chosen:
            return
        self.chosen[slot] = cmd
        self.pending.pop(cmd[0], None)
        while self.applied in self.chosen:
            c = self.chosen[self.applied]
            if c != NOOP and c[0] not in self.applied_ids:
                self.applied_ids.add(c[0])
                self.applied_log.append(c)
                self.store[c[1]] = c[2]
            self.applied += 1


class ReplicatedLog:
    """A cluster of :class:`Replica` objects plus client helpers."""

    def __init__(self, n: int = 5, seed: int = 0, drop: float = 0.0, dup: float = 0.0,
                 **replica_kwargs: Any) -> None:
        self.n = n
        self.net = Network(seed=seed, drop=drop, dup=dup)
        self.ledger = Ledger(n)
        self.replicas = [Replica(i, n, self.ledger, seed, **replica_kwargs) for i in range(n)]
        for r in self.replicas:
            self.net.register(r)
        self.net.start()
        self.submitted: list[str] = []

    def submit(self, cmd_id: str, key: str, value: int, to: int = 0) -> Command:
        cmd: Command = (cmd_id, key, value)
        self.submitted.append(cmd_id)
        self.net.send(to, to, ClientRequest(cmd))
        return cmd

    def leader(self) -> Optional[Replica]:
        leaders = [r for r in self.replicas if r.is_leader and r.node_id not in self.net.crashed]
        return max(leaders, key=lambda r: r.ballot) if leaders else None

    def alive(self) -> list[Replica]:
        return [r for r in self.replicas if r.node_id not in self.net.crashed]

    def all_applied(self, ids: Optional[list[str]] = None) -> bool:
        want = set(ids if ids is not None else self.submitted)
        return all(want <= r.applied_ids for r in self.alive())

    def run_until_applied(self, max_time: int, ids: Optional[list[str]] = None) -> bool:
        return self.net.run(self.net.now + max_time, lambda: self.all_applied(ids))

    def run_for(self, ticks: int) -> None:
        self.net.run(self.net.now + ticks)
