"""Monotone radix heap for non-negative integer keys."""
from __future__ import annotations

from typing import Any

from .core import EmptyHeapError, PriorityQueue


class RadixHeap(PriorityQueue):
    """Radix heap (Ahuja, Mehlhorn, Orlin, Tarjan 1990).

    Keys must be non-negative integers and every pushed key must be at
    least the key of the most recently popped element (monotone use, as
    in Dijkstra).  An element with key ``k`` lives in bucket
    ``bit_length(k xor last)``; popping redistributes the first non-empty
    bucket relative to its new minimum.  Amortised cost is O(log C) per
    element for maximum key C, and there is no decrease_key: Dijkstra uses
    lazy insertion instead.
    """

    name = "radix heap"
    supports_decrease_key = False
    _BUCKETS = 65

    def __init__(self) -> None:
        super().__init__()
        self._last = 0
        self._b: list[list[tuple[int, Any]]] = [[] for _ in range(self._BUCKETS)]

    def _bucket(self, key: int) -> int:
        return (key ^ self._last).bit_length()

    def push(self, key: int, value: Any = None) -> None:
        if key < self._last:
            raise ValueError("radix heap keys must be monotone non-decreasing")
        if key < 0 or key >= 1 << 64:
            raise ValueError("radix heap keys must be 64-bit non-negative integers")
        self._b[self._bucket(key)].append((key, value))
        self._size += 1
        self.stats.pushes += 1
        return None

    def _refill(self) -> None:
        if self._b[0]:
            return
        i = 1
        while not self._b[i]:
            i += 1
        items = self._b[i]
        self._b[i] = []
        m = items[0][0]
        for k, _ in items[1:]:
            if self._less(k, m):
                m = k
        self._last = m
        for k, v in items:
            self._b[self._bucket(k)].append((k, v))

    def peek(self) -> tuple[Any, Any]:
        if not self._size:
            raise EmptyHeapError("peek from empty heap")
        self._refill()
        return self._b[0][-1]

    def pop(self) -> tuple[Any, Any]:
        if not self._size:
            raise EmptyHeapError("pop from empty heap")
        self._refill()
        self._size -= 1
        self.stats.pops += 1
        return self._b[0].pop()
