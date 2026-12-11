"""Pointer-based meldable heaps: pairing heap and Fibonacci heap."""
from __future__ import annotations

from typing import Any, Iterator

from .core import EmptyHeapError, PriorityQueue


# --------------------------------------------------------------------------
# Pairing heap
# --------------------------------------------------------------------------
class _PNode:
    __slots__ = ("key", "value", "child", "sibling", "prev", "alive")

    def __init__(self, key: Any, value: Any) -> None:
        self.key = key
        self.value = value
        self.child: _PNode | None = None
        self.sibling: _PNode | None = None
        # parent if this is the first child, otherwise the left sibling
        self.prev: _PNode | None = None
        self.alive = True


class PairingHeap(PriorityQueue):
    """Pairing heap (Fredman, Sedgewick, Sleator, Tarjan 1986).

    push and meld are O(1); pop is O(log n) amortised; decrease_key is
    conjectured O(1) amortised and proven O(2^(2 sqrt(log log n)))-ish.
    The two-pass merge is implemented iteratively, so deep heaps do not
    hit the recursion limit.
    """

    name = "pairing heap"

    def __init__(self) -> None:
        super().__init__()
        self._root: _PNode | None = None

    def _link(self, a: _PNode, b: _PNode) -> _PNode:
        if self._less(b.key, a.key):
            a, b = b, a
        b.sibling = a.child
        if a.child is not None:
            a.child.prev = b
        b.prev = a
        a.child = b
        return a

    def push(self, key: Any, value: Any = None) -> _PNode:
        node = _PNode(key, value)
        self._root = node if self._root is None else self._link(self._root, node)
        self._size += 1
        self.stats.pushes += 1
        return node

    def peek(self) -> tuple[Any, Any]:
        if self._root is None:
            raise EmptyHeapError("peek from empty heap")
        return self._root.key, self._root.value

    def pop(self) -> tuple[Any, Any]:
        root = self._root
        if root is None:
            raise EmptyHeapError("pop from empty heap")
        kids: list[_PNode] = []
        c = root.child
        while c is not None:
            nxt = c.sibling
            c.prev = c.sibling = None
            kids.append(c)
            c = nxt
        paired = [
            self._link(kids[i], kids[i + 1]) if i + 1 < len(kids) else kids[i]
            for i in range(0, len(kids), 2)
        ]
        new_root = None
        for t in reversed(paired):
            new_root = t if new_root is None else self._link(t, new_root)
        self._root = new_root
        root.child = None
        root.alive = False
        self._size -= 1
        self.stats.pops += 1
        return root.key, root.value

    def decrease_key(self, handle: _PNode, new_key: Any) -> None:
        if not handle.alive:
            raise ValueError("handle is no longer in the heap")
        if new_key > handle.key:
            raise ValueError("new key is larger than current key")
        handle.key = new_key
        self.stats.decrease_keys += 1
        if handle is self._root:
            return
        p = handle.prev
        assert p is not None
        if p.child is handle:
            p.child = handle.sibling
        else:
            p.sibling = handle.sibling
        if handle.sibling is not None:
            handle.sibling.prev = p
        handle.prev = handle.sibling = None
        assert self._root is not None
        self._root = self._link(self._root, handle)

    def meld(self, other: "PairingHeap") -> None:
        """Absorb ``other`` (which becomes empty) in O(1)."""
        if other is self:
            raise ValueError("cannot meld a heap with itself")
        if other._root is not None:
            self._root = (
                other._root if self._root is None else self._link(self._root, other._root)
            )
        self._size += other._size
        other._root, other._size = None, 0

    def is_valid(self) -> bool:
        """Heap order and back-pointer consistency (for tests)."""
        if self._root is None:
            return self._size == 0
        count, stack = 0, [self._root]
        while stack:
            n = stack.pop()
            count += 1
            c = n.child
            if c is not None and c.prev is not n:
                return False
            while c is not None:
                if c.key < n.key:
                    return False
                if c.sibling is not None and c.sibling.prev is not c:
                    return False
                stack.append(c)
                c = c.sibling
        return count == self._size


# --------------------------------------------------------------------------
# Fibonacci heap
# --------------------------------------------------------------------------
class _FNode:
    __slots__ = ("key", "value", "parent", "child", "left", "right", "degree", "mark", "alive")

    def __init__(self, key: Any, value: Any) -> None:
        self.key = key
        self.value = value
        self.parent: _FNode | None = None
        self.child: _FNode | None = None
        self.left: _FNode = self
        self.right: _FNode = self
        self.degree = 0
        self.mark = False
        self.alive = True


def _ring(start: _FNode | None) -> Iterator[_FNode]:
    """Snapshot of a circular list, safe against mutation while iterating."""
    if start is None:
        return iter(())
    out = [start]
    n = start.right
    while n is not start:
        out.append(n)
        n = n.right
    return iter(out)


class FibonacciHeap(PriorityQueue):
    """Fibonacci heap (Fredman & Tarjan 1987).

    push, peek, meld and decrease_key are O(1) amortised, pop is
    O(log n) amortised.  Trees are kept in circular doubly linked lists;
    pops consolidate roots by degree, and decrease_key performs cascading
    cuts so every node of degree k has size at least F(k+2).
    """

    name = "Fibonacci heap"

    def __init__(self) -> None:
        super().__init__()
        self._min: _FNode | None = None

    # -- ring helpers -----------------------------------------------------
    @staticmethod
    def _splice(a: _FNode, b: _FNode) -> None:
        """Concatenate the circular lists containing ``a`` and ``b``."""
        a_right, b_left = a.right, b.left
        a.right, b.left = b, a
        b_left.right, a_right.left = a_right, b_left

    @staticmethod
    def _unlink(x: _FNode) -> None:
        x.left.right = x.right
        x.right.left = x.left
        x.left = x.right = x

    def _add_root(self, x: _FNode) -> None:
        x.parent = None
        if self._min is None:
            x.left = x.right = x
            self._min = x
        else:
            self._splice(self._min, x)
            if self._less(x.key, self._min.key):
                self._min = x

    # -- public API -------------------------------------------------------
    def push(self, key: Any, value: Any = None) -> _FNode:
        node = _FNode(key, value)
        self._add_root(node)
        self._size += 1
        self.stats.pushes += 1
        return node

    def peek(self) -> tuple[Any, Any]:
        if self._min is None:
            raise EmptyHeapError("peek from empty heap")
        return self._min.key, self._min.value

    def pop(self) -> tuple[Any, Any]:
        z = self._min
        if z is None:
            raise EmptyHeapError("pop from empty heap")
        for c in _ring(z.child):
            c.parent = None
        if z.child is not None:
            self._splice(z, z.child)
            z.child = None
        roots = [r for r in _ring(z) if r is not z]
        self._unlink(z)
        z.alive = False
        self._size -= 1
        self.stats.pops += 1
        self._min = None
        self._consolidate(roots)
        return z.key, z.value

    def _consolidate(self, roots: list[_FNode]) -> None:
        table: dict[int, _FNode] = {}
        for w in roots:
            w.left = w.right = w
            d = w.degree
            while d in table:
                y = table.pop(d)
                if self._less(y.key, w.key):
                    w, y = y, w
                self._make_child(y, w)
                d += 1
            table[d] = w
        self._min = None
        for r in table.values():
            r.left = r.right = r
            self._add_root(r)

    def _make_child(self, y: _FNode, w: _FNode) -> None:
        y.parent = w
        y.mark = False
        y.left = y.right = y
        if w.child is None:
            w.child = y
        else:
            self._splice(w.child, y)
        w.degree += 1

    def decrease_key(self, handle: _FNode, new_key: Any) -> None:
        if not handle.alive:
            raise ValueError("handle is no longer in the heap")
        if new_key > handle.key:
            raise ValueError("new key is larger than current key")
        handle.key = new_key
        self.stats.decrease_keys += 1
        p = handle.parent
        if p is not None and self._less(handle.key, p.key):
            self._cut(handle, p)
            while p.parent is not None:
                if not p.mark:
                    p.mark = True
                    break
                gp = p.parent
                self._cut(p, gp)
                p = gp
        assert self._min is not None
        if self._less(handle.key, self._min.key):
            self._min = handle

    def _cut(self, x: _FNode, p: _FNode) -> None:
        if x.right is x:
            p.child = None
        else:
            if p.child is x:
                p.child = x.right
            self._unlink(x)
        p.degree -= 1
        x.mark = False
        x.left = x.right = x
        self._splice(self._min, x)  # type: ignore[arg-type]
        x.parent = None

    def meld(self, other: "FibonacciHeap") -> None:
        """Absorb ``other`` (which becomes empty) in O(1)."""
        if other is self:
            raise ValueError("cannot meld a heap with itself")
        if other._min is not None:
            if self._min is None:
                self._min = other._min
            else:
                self._splice(self._min, other._min)
                if self._less(other._min.key, self._min.key):
                    self._min = other._min
        self._size += other._size
        other._min, other._size = None, 0

    def is_valid(self) -> bool:
        """Heap order, parent pointers, degrees and size (for tests)."""
        count = 0

        def walk(first: _FNode | None, parent: _FNode | None) -> bool:
            nonlocal count
            n_kids = 0
            for n in _ring(first):
                count += 1
                n_kids += 1
                if n.parent is not parent or n.right.left is not n:
                    return False
                if parent is not None and n.key < parent.key:
                    return False
                if not walk(n.child, n):
                    return False
                if n.degree != sum(1 for _ in _ring(n.child)):
                    return False
            return True

        if self._min is None:
            return self._size == 0
        if not walk(self._min, None):
            return False
        return count == self._size and all(self._min.key <= r.key for r in _ring(self._min))
