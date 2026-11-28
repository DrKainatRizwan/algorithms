"""Deterministic discrete-event network with loss, duplication and partitions."""
from __future__ import annotations

import heapq
import random
from collections import Counter
from typing import Any, Callable, Optional

from .messages import Timeout


class Node:
    """Base class for simulated processes."""

    node_id: int
    net: "Network"

    def on_start(self) -> None:  # pragma: no cover - interface
        pass

    def on_message(self, src: int, msg: Any) -> None:  # pragma: no cover
        raise NotImplementedError

    def on_recover(self) -> None:
        pass


class Network:
    """Message-passing simulator driven by a seeded RNG.

    Time is an integer tick count.  Messages are delayed uniformly in
    ``delay`` ticks, may be dropped or duplicated, and are discarded when the
    endpoints are partitioned or the destination is crashed.  Timers and
    self-addressed messages are reliable.
    """

    def __init__(self, seed: int = 0, drop: float = 0.0, dup: float = 0.0,
                 delay: tuple[int, int] = (1, 3)) -> None:
        self.rng = random.Random(seed)
        self.drop = drop
        self.dup = dup
        self.delay = delay
        self.now = 0
        self.nodes: dict[int, Node] = {}
        self.crashed: set[int] = set()
        self._groups: Optional[list[set[int]]] = None
        self._heap: list[tuple[int, int, int, int, Any, bool]] = []
        self._seq = 0
        self.sent: Counter[str] = Counter()
        self.delivered = 0
        self.dropped = 0

    # -- topology ------------------------------------------------------
    def register(self, node: Node) -> None:
        self.nodes[node.node_id] = node
        node.net = self

    def partition(self, *groups: set[int]) -> None:
        self._groups = [set(g) for g in groups]

    def heal(self) -> None:
        self._groups = None

    def connected(self, a: int, b: int) -> bool:
        if self._groups is None or a == b:
            return True
        return any(a in g and b in g for g in self._groups)

    def crash(self, node_id: int) -> None:
        self.crashed.add(node_id)

    def recover(self, node_id: int) -> None:
        if node_id in self.crashed:
            self.crashed.discard(node_id)
            self.nodes[node_id].on_recover()

    # -- sending -------------------------------------------------------
    def _push(self, at: int, src: int, dst: int, msg: Any, reliable: bool) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (at, self._seq, src, dst, msg, reliable))

    def send(self, src: int, dst: int, msg: Any) -> None:
        self.sent[type(msg).__name__] += 1
        if src == dst:
            self._push(self.now, src, dst, msg, True)
            return
        if self.rng.random() < self.drop:
            self.dropped += 1
            return
        copies = 2 if self.rng.random() < self.dup else 1
        for _ in range(copies):
            d = self.rng.randint(*self.delay)
            self._push(self.now + d, src, dst, msg, False)

    def broadcast(self, src: int, msg: Any) -> None:
        for dst in sorted(self.nodes):
            self.send(src, dst, msg)

    def set_timer(self, node_id: int, delay: int, kind: str, token: int = 0) -> None:
        self._push(self.now + delay, node_id, node_id, Timeout(kind, token), True)

    # -- execution -----------------------------------------------------
    def start(self) -> None:
        for nid in sorted(self.nodes):
            self.nodes[nid].on_start()

    def step(self) -> bool:
        """Deliver the next event; return False when the queue is empty."""
        if not self._heap:
            return False
        at, _, src, dst, msg, reliable = heapq.heappop(self._heap)
        self.now = max(self.now, at)
        if dst in self.crashed:
            self.dropped += 1
            return True
        if not reliable and not self.connected(src, dst):
            self.dropped += 1
            return True
        self.delivered += 1
        self.nodes[dst].on_message(src, msg)
        return True

    def run(self, until: int, stop: Optional[Callable[[], bool]] = None,
            max_events: int = 2_000_000) -> bool:
        """Run until time ``until`` or ``stop()`` is true; return ``stop()``."""
        events = 0
        while self._heap and self._heap[0][0] <= until and events < max_events:
            self.step()
            events += 1
            if stop is not None and stop():
                return True
        if self.now < until and not self._heap:
            self.now = until
        return bool(stop and stop())

    def total_sent(self, exclude: tuple[str, ...] = ("Heartbeat",)) -> int:
        return sum(v for k, v in self.sent.items() if k not in exclude)
