"""Clients, cluster assembly, fault injection and correctness invariants."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .messages import KeyRing, Reply, Request, digest_of
from .network import EventLoop, Network
from .replica import PBFTConfig, Replica, primary_of


class Client:
    """Closed-loop client: waits for f+1 matching replies before the next operation."""

    def __init__(self, cid: str, ops: list[str], n: int, net: Network, loop: EventLoop,
                 ring: KeyRing, timeout: float = 1.0, start: float = 0.0):
        self.cid, self.ops, self.n = cid, ops, n
        self.f = (n - 1) // 3
        self.net, self.loop, self.ring = net, loop, ring
        self.signer = ring.signer(cid)
        self.timeout = timeout
        self.view_guess = 0
        self.index = 0
        self.current: Optional[Request] = None
        self.votes: dict[str, set[int]] = {}
        self.sent_at = 0.0
        self.timer = None
        self.latencies: list[float] = []
        self.results: list[str] = []
        self.retransmits = 0
        net.register(cid, self)
        loop.schedule(start, self._next)

    @property
    def done(self) -> bool:
        return self.index >= len(self.ops) and self.current is None

    def _next(self) -> None:
        if self.index >= len(self.ops):
            return
        self.index += 1
        self.current = self.signer.sign(Request(self.cid, self.index, self.ops[self.index - 1]))
        self.votes = {}
        self.sent_at = self.loop.now
        self.net.send(self.cid, primary_of(self.view_guess, self.n), self.current)
        self._arm()

    def _arm(self) -> None:
        self.timer = self.loop.schedule(self.timeout, self._on_timeout)

    def _on_timeout(self) -> None:
        if self.current is None:
            return
        self.retransmits += 1
        for r in range(self.n):
            self.net.send(self.cid, r, self.current)
        self._arm()

    def receive(self, msg: object) -> None:
        if not isinstance(msg, Reply) or self.current is None or not self.ring.verify(msg):
            return
        if msg.timestamp != self.current.timestamp or msg.client != self.cid:
            return
        self.view_guess = max(self.view_guess, msg.view)
        voters = self.votes.setdefault(msg.result, set())
        voters.add(msg.sender)
        if len(voters) >= self.f + 1:
            self.results.append(msg.result)
            self.latencies.append(self.loop.now - self.sent_at)
            self.current = None
            if self.timer is not None:
                self.timer.cancel()
            self._next()


@dataclass
class SimResult:
    completed: int
    expected: int
    time: float
    messages: int
    latencies: list[float]
    views: list[int]
    view_changes: int
    safety_ok: bool
    by_type: dict[str, int] = field(default_factory=dict)

    @property
    def mean_latency(self) -> float:
        return sum(self.latencies) / len(self.latencies) if self.latencies else float("nan")

    @property
    def max_latency(self) -> float:
        return max(self.latencies, default=float("nan"))


class Cluster:
    """A PBFT group of ``n = 3f + 1`` replicas plus clients on one simulated network."""

    def __init__(self, f: int = 1, seed: int = 0, byzantine: Optional[dict[int, type[Replica]]] = None,
                 config: Optional[PBFTConfig] = None, drop_rate: float = 0.0,
                 min_delay: float = 0.005, max_delay: float = 0.02, client_timeout: float = 1.0):
        self.f, self.n = f, 3 * f + 1
        self.loop = EventLoop()
        self.net = Network(self.loop, seed=seed, min_delay=min_delay, max_delay=max_delay, drop_rate=drop_rate)
        self.ring = KeyRing(seed)
        self.config = config or PBFTConfig()
        byz = byzantine or {}
        self.replicas: list[Replica] = [
            byz.get(r, Replica)(r, self.n, self.net, self.loop, self.ring, self.config)
            for r in range(self.n)
        ]
        self.faulty: set[int] = set(byz)
        self.clients: list[Client] = []
        self.client_timeout = client_timeout

    def add_client(self, cid: str, ops: list[str], start: float = 0.0) -> Client:
        c = Client(cid, ops, self.n, self.net, self.loop, self.ring, self.client_timeout, start)
        self.clients.append(c)
        return c

    def crash(self, rid: int) -> None:
        self.replicas[rid].crash()
        self.faulty.add(rid)

    def crash_at(self, t: float, rid: int) -> None:
        self.loop.schedule(max(0.0, t - self.loop.now), lambda: self.crash(rid))

    @property
    def honest(self) -> list[Replica]:
        return [r for r in self.replicas if r.rid not in self.faulty]

    def run(self, until: float = 60.0, settle: float = 0.5) -> SimResult:
        """Run until every client finished (or ``until``), then let in-flight messages settle."""
        self.loop.run(until, stop_when=lambda: all(c.done for c in self.clients))
        if all(c.done for c in self.clients):
            self.loop.run(self.loop.now + settle)
        return self.result()

    def result(self) -> SimResult:
        lat = [x for c in self.clients for x in c.latencies]
        return SimResult(
            completed=sum(len(c.results) for c in self.clients),
            expected=sum(len(c.ops) for c in self.clients),
            time=self.loop.now, messages=self.net.total_sent, latencies=lat,
            views=[r.view for r in self.honest],
            view_changes=sum(r.view_changes_started for r in self.honest),
            safety_ok=check_agreement(self.honest) and check_validity(self.honest, self.clients),
            by_type=dict(self.net.sent),
        )


# ---------------------------------------------------------------- invariants
def check_agreement(replicas: list[Replica]) -> bool:
    """Total order: the executed logs of correct replicas are prefixes of one another."""
    logs = [[digest_of(op) for op in r.executed] for r in replicas]
    for a in logs:
        for b in logs:
            k = min(len(a), len(b))
            if a[:k] != b[:k]:
                return False
    return True


def check_validity(replicas: list[Replica], clients: list[Client]) -> bool:
    """Every executed non-null request carries a genuine client signature."""
    ring = replicas[0].ring if replicas else None
    for r in replicas:
        seen: set[tuple[str, int]] = set()
        for op in r.executed:
            if op is None:
                continue
            if ring is not None and not ring.verify(op):
                return False
            seen.add((op.client, op.timestamp))
    return True


def check_client_results(cluster: Cluster) -> bool:
    """Clients' accepted results match a sequential replay by an honest replica."""
    ref = max(cluster.honest, key=lambda r: r.last_exec)
    replay: dict[str, list[str]] = {}
    from .replica import KVStore
    app = KVStore()
    for op in ref.executed:
        if op is None:
            continue
        key = (op.client, op.timestamp)
        replay.setdefault(op.client, [])
        replay[op.client].append(app.apply(op.op))
    for c in cluster.clients:
        # clients execute sequentially so each result is at the matching position
        for i, res in enumerate(c.results):
            if i >= len(replay.get(c.cid, [])) or replay[c.cid][i] != res:
                return False
    return True
