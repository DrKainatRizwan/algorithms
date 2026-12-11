"""Shared interface and operation counters for the priority queues."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class OpStats:
    """Counts of primitive operations performed by a heap."""

    comparisons: int = 0
    pushes: int = 0
    pops: int = 0
    decrease_keys: int = 0

    def reset(self) -> None:
        self.comparisons = self.pushes = self.pops = self.decrease_keys = 0


class EmptyHeapError(IndexError):
    """Raised when popping or peeking an empty heap."""


class PriorityQueue(ABC):
    """Min-priority queue with handle-based ``decrease_key``.

    ``push`` returns an opaque handle that can later be passed to
    :meth:`decrease_key`.  Every key comparison goes through :meth:`_less`
    so that the comparison counts of different structures are comparable.
    """

    supports_decrease_key: bool = True
    name: str = "heap"

    def __init__(self) -> None:
        self.stats = OpStats()
        self._size = 0

    def _less(self, a: Any, b: Any) -> bool:
        self.stats.comparisons += 1
        return a < b

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    @abstractmethod
    def push(self, key: Any, value: Any = None) -> Any:
        """Insert ``(key, value)`` and return a handle."""

    @abstractmethod
    def peek(self) -> tuple[Any, Any]:
        """Return the minimum ``(key, value)`` without removing it."""

    @abstractmethod
    def pop(self) -> tuple[Any, Any]:
        """Remove and return the minimum ``(key, value)``."""

    def decrease_key(self, handle: Any, new_key: Any) -> None:
        raise NotImplementedError(f"{self.name} does not support decrease_key")

    def drain(self) -> list[tuple[Any, Any]]:
        """Pop everything, returning items in non-decreasing key order."""
        out = []
        while self:
            out.append(self.pop())
        return out
