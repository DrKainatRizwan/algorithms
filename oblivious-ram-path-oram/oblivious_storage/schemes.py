"""Common ORAM interface, the leaky baseline and two classical constructions."""

from __future__ import annotations

import abc
import hashlib
import math
import random
import struct
from typing import Callable

from .oblivious_sort import oblivious_sort
from .storage import BlockCipher, UntrustedServer

Update = Callable[[bytes], bytes]

# tag, block identifier, freshness rank (0 = newest)
_HEADER = struct.Struct(">QqB")
_FILLER = -1
_MAX_TAG = 2**64 - 1


class ORAM(abc.ABC):
    """A logical array of ``n`` fixed-size blocks kept on an untrusted server."""

    def __init__(self, n: int, block_size: int, seed: int = 0,
                 record_trace: bool = True) -> None:
        if n <= 0 or block_size <= 0:
            raise ValueError("n and block_size must be positive")
        self.n = n
        self.block_size = block_size
        # A seeded generator keeps experiments repeatable. A deployment would
        # draw keys and leaves from the ``secrets`` module instead.
        self.rng = random.Random(seed)
        self.cipher = BlockCipher(self.rng.randbytes(32))
        self.record_trace = record_trace
        self.server: UntrustedServer

    @abc.abstractmethod
    def access(self, address: int, update: Update | None = None) -> bytes:
        """Return the block at ``address``, replacing it by ``update(old)``."""

    def read(self, address: int) -> bytes:
        """Return the current contents of a block."""
        return self.access(address)

    def write(self, address: int, data: bytes) -> None:
        """Overwrite a block; short payloads are zero padded."""
        padded = self._pad(data)
        self.access(address, lambda _old: padded)

    def _pad(self, data: bytes) -> bytes:
        if len(data) > self.block_size:
            raise ValueError("data longer than block size")
        return data.ljust(self.block_size, b"\0")

    def _check(self, address: int) -> None:
        if not 0 <= address < self.n:
            raise IndexError(f"address {address} out of range")


class DirectStore(ORAM):
    """Encrypted storage with a secret, fixed placement and no obliviousness.

    Contents and addresses are hidden, but the same logical block always lives
    in the same slot, so frequencies and correlations leak.
    """

    def __init__(self, n: int, block_size: int, seed: int = 0,
                 record_trace: bool = True) -> None:
        super().__init__(n, block_size, seed, record_trace)
        self.placement = list(range(n))
        self.rng.shuffle(self.placement)
        self.server = UntrustedServer(n, record_trace)
        for slot in range(n):
            self.server.write(slot, self.cipher.encrypt(bytes(block_size), slot))
        self.server.reset_statistics()

    def access(self, address: int, update: Update | None = None) -> bytes:
        self._check(address)
        slot = self.placement[address]
        old = self.cipher.decrypt(self.server.read(slot), slot)
        new = old if update is None else self._pad(update(old))
        self.server.write(slot, self.cipher.encrypt(new, slot))
        return old


class LinearScanORAM(ORAM):
    """Touch and re-encrypt every block on every access: perfect but O(n)."""

    def __init__(self, n: int, block_size: int, seed: int = 0,
                 record_trace: bool = True) -> None:
        super().__init__(n, block_size, seed, record_trace)
        self.server = UntrustedServer(n, record_trace)
        for slot in range(n):
            self.server.write(slot, self.cipher.encrypt(bytes(block_size), slot))
        self.server.reset_statistics()

    def access(self, address: int, update: Update | None = None) -> bytes:
        self._check(address)
        result = b""
        for slot in range(self.n):
            block = self.cipher.decrypt(self.server.read(slot), slot)
            if slot == address:
                result = block
                if update is not None:
                    block = self._pad(update(block))
            self.server.write(slot, self.cipher.encrypt(block, slot))
        return result


class SquareRootORAM(ORAM):
    """The square-root construction of Goldreich and Ostrovsky.

    Server layout: ``n + s`` main slots (real blocks and ``s`` dummies, ordered
    by a pseudo-random tag) followed by a shelter of ``s`` slots, where
    ``s = ceil(sqrt(n))``. Each access scans the shelter, binary searches the
    main area for one not-yet-used tag and rewrites the shelter. After ``s``
    accesses the whole structure is obliviously reshuffled.
    """

    def __init__(self, n: int, block_size: int, seed: int = 0,
                 record_trace: bool = True) -> None:
        super().__init__(n, block_size, seed, record_trace)
        self.s = math.isqrt(n - 1) + 1
        self.main_size = n + self.s
        self.server = UntrustedServer(n + 2 * self.s, record_trace)
        self.count = 0
        self.epochs = 0
        self._epoch_key = self.rng.randbytes(16)
        for slot in range(self.main_size):
            self._store(slot, self._tag(slot), slot, 1, bytes(block_size))
        for slot in range(self.main_size, len(self.server)):
            self._store(slot, _MAX_TAG, _FILLER, 0, bytes(block_size))
        oblivious_sort(self.server, self.cipher, 0, self.main_size, self._by_tag)
        self.server.reset_statistics()

    def _tag(self, identifier: int) -> int:
        digest = hashlib.sha256(self._epoch_key + identifier.to_bytes(8, "big"))
        return int.from_bytes(digest.digest()[:7], "big")

    def _store(self, slot: int, tag: int, ident: int, rank: int,
               data: bytes) -> None:
        plain = _HEADER.pack(tag, ident, rank) + data
        self.server.write(slot, self.cipher.encrypt(plain, slot))

    def _load(self, slot: int) -> tuple[int, int, int, bytes]:
        plain = self.cipher.decrypt(self.server.read(slot), slot)
        return (*_HEADER.unpack_from(plain), plain[_HEADER.size:])

    @staticmethod
    def _by_tag(plain: bytes) -> int:
        return _HEADER.unpack_from(plain)[0]

    @staticmethod
    def _by_identity(plain: bytes) -> tuple[bool, int, int]:
        _, ident, rank = _HEADER.unpack_from(plain)
        return ident == _FILLER, ident, rank

    def _search(self, tag: int) -> bytes:
        low, high = 0, self.main_size - 1
        while low <= high:
            mid = (low + high) // 2
            found, _, _, data = self._load(mid)
            if found == tag:
                return data
            if found < tag:
                low = mid + 1
            else:
                high = mid - 1
        raise KeyError("tag missing from main area")

    def access(self, address: int, update: Update | None = None) -> bytes:
        self._check(address)
        shelter = [self._load(self.main_size + i) for i in range(self.s)]
        hit = next((i for i, item in enumerate(shelter) if item[1] == address),
                   None)
        if hit is None:
            old = self._search(self._tag(address))
        else:
            # Burn the next unused dummy so the main area is probed regardless.
            self._search(self._tag(self.n + self.count))
            old = shelter[hit][3]
        new = old if update is None else self._pad(update(old))
        if hit is None:
            shelter[self.count] = (_MAX_TAG, address, 0, new)
        else:
            shelter[hit] = (_MAX_TAG, address, 0, new)
        for i, item in enumerate(shelter):
            self._store(self.main_size + i, *item)
        self.count += 1
        if self.count == self.s:
            self._reshuffle()
        return old

    def _reshuffle(self) -> None:
        """Merge the shelter into the main area under a fresh epoch key."""
        total = len(self.server)
        # Group copies of a block together, newest first.
        oblivious_sort(self.server, self.cipher, 0, total, self._by_identity)
        self._epoch_key = self.rng.randbytes(16)
        previous = _FILLER
        for slot in range(total):
            _, ident, _, data = self._load(slot)
            if ident == _FILLER or ident == previous:
                self._store(slot, _MAX_TAG, _FILLER, 0, data)
            else:
                self._store(slot, self._tag(ident), ident, 1, data)
                previous = ident
        oblivious_sort(self.server, self.cipher, 0, total, self._by_tag)
        self.count = 0
        self.epochs += 1
