"""Implicit d-ary heap stored in a Python list with position tracking."""
from __future__ import annotations

from typing import Any

from .core import EmptyHeapError, PriorityQueue


class _Node:
    __slots__ = ("key", "value", "index")

    def __init__(self, key: Any, value: Any, index: int) -> None:
        self.key = key
        self.value = value
        self.index = index  # -1 once removed


class DAryHeap(PriorityQueue):
    """Array-backed d-ary min-heap.

    Push is O(log_d n), pop is O(d log_d n) and decrease_key is O(log_d n).
    Larger ``d`` trades cheaper decrease_key for costlier pop, which suits
    Dijkstra on dense graphs (Johnson, 1975).
    """

    def __init__(self, d: int = 2) -> None:
        super().__init__()
        if d < 2:
            raise ValueError("arity must be at least 2")
        self.d = d
        self.name = f"{d}-ary heap"
        self._a: list[_Node] = []

    def _swap_in(self, node: _Node, i: int) -> None:
        self._a[i] = node
        node.index = i

    def _sift_up(self, node: _Node) -> None:
        i = node.index
        a = self._a
        while i > 0:
            p = (i - 1) // self.d
            if self._less(node.key, a[p].key):
                self._swap_in(a[p], i)
                i = p
            else:
                break
        self._swap_in(node, i)

    def _sift_down(self, node: _Node) -> None:
        a, d, n = self._a, self.d, len(self._a)
        i = node.index
        while True:
            first = d * i + 1
            if first >= n:
                break
            best = first
            for c in range(first + 1, min(first + d, n)):
                if self._less(a[c].key, a[best].key):
                    best = c
            if self._less(a[best].key, node.key):
                self._swap_in(a[best], i)
                i = best
            else:
                break
        self._swap_in(node, i)

    def push(self, key: Any, value: Any = None) -> _Node:
        node = _Node(key, value, len(self._a))
        self._a.append(node)
        self._size += 1
        self.stats.pushes += 1
        self._sift_up(node)
        return node

    def peek(self) -> tuple[Any, Any]:
        if not self._a:
            raise EmptyHeapError("peek from empty heap")
        return self._a[0].key, self._a[0].value

    def pop(self) -> tuple[Any, Any]:
        if not self._a:
            raise EmptyHeapError("pop from empty heap")
        top = self._a[0]
        last = self._a.pop()
        self._size -= 1
        self.stats.pops += 1
        if self._a:
            last.index = 0
            self._a[0] = last
            self._sift_down(last)
        top.index = -1
        return top.key, top.value

    def decrease_key(self, handle: _Node, new_key: Any) -> None:
        if handle.index < 0:
            raise ValueError("handle is no longer in the heap")
        if new_key > handle.key:
            raise ValueError("new key is larger than current key")
        handle.key = new_key
        self.stats.decrease_keys += 1
        self._sift_up(handle)

    def delete(self, handle: _Node) -> None:
        """Remove an arbitrary element in O(d log_d n)."""
        if handle.index < 0:
            raise ValueError("handle is no longer in the heap")
        i = handle.index
        last = self._a.pop()
        self._size -= 1
        handle.index = -1
        if i < len(self._a):
            last.index = i
            self._a[i] = last
            self._sift_up(last)
            self._sift_down(last)

    def is_valid(self) -> bool:
        """Check the heap property and index bookkeeping (for tests)."""
        for i, node in enumerate(self._a):
            if node.index != i:
                return False
            if i and self._a[(i - 1) // self.d].key > node.key:
                return False
        return True


class BinaryHeap(DAryHeap):
    """Classic binary heap (``d = 2``)."""

    def __init__(self) -> None:
        super().__init__(2)
        self.name = "binary heap"
