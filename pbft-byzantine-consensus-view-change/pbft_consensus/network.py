"""Deterministic discrete-event loop and a lossy, partitionable network."""
from __future__ import annotations

import heapq
import itertools
import random
from collections import Counter
from typing import Any, Callable, Optional, Protocol


class Timer:
    """Handle for a scheduled callback; ``cancel`` makes it a no-op."""

    __slots__ = ("cancelled",)

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class EventLoop:
    """Min-heap of timestamped callbacks with a virtual clock."""

    def __init__(self) -> None:
        self.now = 0.0
        self._heap: list[tuple[float, int, Timer, Callable[[], None]]] = []
        self._tie = itertools.count()
        self.events_run = 0

    def schedule(self, delay: float, fn: Callable[[], None]) -> Timer:
        timer = Timer()
        heapq.heappush(self._heap, (self.now + max(0.0, delay), next(self._tie), timer, fn))
        return timer

    def run(self, until: float, stop_when: Optional[Callable[[], bool]] = None) -> float:
        """Run events up to virtual time ``until`` or until ``stop_when()`` holds."""
        while self._heap and self._heap[0][0] <= until:
            t, _, timer, fn = heapq.heappop(self._heap)
            if timer.cancelled:
                continue
            self.now = t
            fn()
            self.events_run += 1
            if stop_when is not None and stop_when():
                break
        return self.now

    def pending(self) -> int:
        return sum(1 for e in self._heap if not e[2].cancelled)


class Node(Protocol):
    def receive(self, msg: Any) -> None: ...


class Network:
    """Point-to-point delivery with random latency, loss and partitions."""

    def __init__(self, loop: EventLoop, seed: int = 0, min_delay: float = 0.005,
                 max_delay: float = 0.02, drop_rate: float = 0.0):
        self.loop = loop
        self.rng = random.Random(seed)
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.drop_rate = drop_rate
        self.nodes: dict[Any, Node] = {}
        self._groups: Optional[list[set]] = None
        self.sent: Counter[str] = Counter()
        self.delivered = 0
        self.dropped = 0

    def register(self, ident: Any, node: Node) -> None:
        self.nodes[ident] = node

    # -- fault injection -------------------------------------------------
    def partition(self, *groups: set) -> None:
        """Only nodes inside the same group can talk; unlisted nodes are isolated."""
        self._groups = [set(g) for g in groups]

    def heal(self) -> None:
        self._groups = None

    def _connected(self, a: Any, b: Any) -> bool:
        if self._groups is None:
            return True
        return any(a in g and b in g for g in self._groups)

    # -- delivery ----------------------------------------------------------
    def send(self, src: Any, dst: Any, msg: Any) -> None:
        self.sent[type(msg).__name__] += 1
        if not self._connected(src, dst) or self.rng.random() < self.drop_rate:
            self.dropped += 1
            return
        delay = self.rng.uniform(self.min_delay, self.max_delay)
        self.loop.schedule(delay, lambda: self._deliver(src, dst, msg))

    def _deliver(self, src: Any, dst: Any, msg: Any) -> None:
        if not self._connected(src, dst):  # partition raised while in flight
            self.dropped += 1
            return
        node = self.nodes.get(dst)
        if node is not None:
            self.delivered += 1
            node.receive(msg)

    @property
    def total_sent(self) -> int:
        return sum(self.sent.values())
