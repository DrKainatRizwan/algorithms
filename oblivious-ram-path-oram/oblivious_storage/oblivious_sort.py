"""Data-independent sorting with Batcher's odd-even merge network."""

from __future__ import annotations

from typing import Any, Callable, Iterator

from .storage import BlockCipher, UntrustedServer


def comparator_network(n: int) -> Iterator[tuple[int, int]]:
    """Yield the comparators ``(i, j)`` of Batcher's network for ``n`` wires.

    The sequence depends only on ``n``, never on the values being sorted. It
    works for any ``n``, not just powers of two, and has O(n log^2 n) size.
    """
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        yield i + j, i + j + k
            k //= 2
        p *= 2


def oblivious_sort(
    server: UntrustedServer,
    cipher: BlockCipher,
    start: int,
    length: int,
    key: Callable[[bytes], Any],
) -> None:
    """Sort an encrypted server region in place without leaking the order.

    Each comparator reads both slots and writes both back under fresh
    encryption, so the server cannot tell whether a swap happened.
    """
    for a, b in comparator_network(length):
        i, j = start + a, start + b
        x = cipher.decrypt(server.read(i), i)
        y = cipher.decrypt(server.read(j), j)
        if key(x) > key(y):
            x, y = y, x
        server.write(i, cipher.encrypt(x, i))
        server.write(j, cipher.encrypt(y, j))
