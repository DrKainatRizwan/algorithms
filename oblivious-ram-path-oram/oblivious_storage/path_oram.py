"""Path ORAM with optional recursion and Merkle-tree integrity."""

from __future__ import annotations

import hashlib
import struct
from typing import Protocol

from .schemes import ORAM, Update
from .storage import IntegrityError, UntrustedServer

# block identifier (-1 for a dummy), assigned leaf
_HEADER = struct.Struct(">qI")
_DUMMY = -1
_UNSET = 0xFFFFFFFF
_EMPTY_HASH = bytes(32)


class PositionMap(Protocol):
    """Client-side mapping from block address to tree leaf."""

    def exchange(self, address: int, new_leaf: int) -> int | None:
        """Store ``new_leaf`` and return the previous one, if any."""


class LocalPositionMap:
    """Position map held entirely in client memory."""

    def __init__(self) -> None:
        self.table: dict[int, int] = {}

    def exchange(self, address: int, new_leaf: int) -> int | None:
        old = self.table.get(address)
        self.table[address] = new_leaf
        return old


class RecursivePositionMap:
    """Position map packed into a smaller Path ORAM, applied recursively."""

    def __init__(self, n: int, fanout: int, threshold: int, seed: int,
                 bucket_size: int) -> None:
        if fanout < 2:
            raise ValueError("fanout must be at least 2")
        self.fanout = fanout
        blocks = (n + fanout - 1) // fanout
        inner = (
            RecursivePositionMap(blocks, fanout, threshold, seed + 1,
                                 bucket_size)
            if blocks > threshold else None
        )
        self.oram = PathORAM(blocks, 4 * fanout, bucket_size=bucket_size,
                             seed=seed, position_map=inner)

    def exchange(self, address: int, new_leaf: int) -> int | None:
        block, offset = divmod(address, self.fanout)
        previous: list[int] = []

        def patch(data: bytes) -> bytes:
            # Entries are stored as leaf + 1 so that zero means "unassigned".
            entries = list(struct.unpack(f">{self.fanout}I", data))
            previous.append(entries[offset])
            entries[offset] = new_leaf + 1
            return struct.pack(f">{self.fanout}I", *entries)

        self.oram.access(block, patch)
        return previous[0] - 1 if previous[0] else None


class PathORAM(ORAM):
    """Path ORAM (Stefanov et al.).

    Blocks live in a complete binary tree of buckets with ``bucket_size`` slots.
    Invariant: a block mapped to leaf ``x`` is in the stash or in some bucket on
    the path from the root to ``x``. Each access reads one path, remaps the
    requested block to a fresh uniform leaf and writes the path back, pushing
    stash blocks as deep as the invariant allows.

    ``remap=False`` deliberately disables the remapping step to show why the
    security argument needs it. With ``verify=True`` the client keeps a single
    Merkle root that detects any tampering or rollback by the server.
    """

    def __init__(self, n: int, block_size: int, bucket_size: int = 4,
                 seed: int = 0, record_trace: bool = True,
                 position_map: PositionMap | None = None,
                 remap: bool = True, verify: bool = False) -> None:
        super().__init__(n, block_size, seed, record_trace)
        if bucket_size < 1:
            raise ValueError("bucket_size must be positive")
        self.z = bucket_size
        self.height = max((n - 1).bit_length(), 1)
        self.leaves = 1 << self.height
        self.buckets = 2 * self.leaves - 1
        self.remap = remap
        self.verify = verify
        self.positions: PositionMap = position_map or LocalPositionMap()
        self.stash: dict[int, tuple[int, bytes]] = {}
        self.stash_history: list[int] = []
        self.leaf_history: list[int] = []
        self.server = UntrustedServer(self.buckets * self.z, record_trace)
        dummy = self._encode(_DUMMY, 0, bytes(block_size))
        for slot in range(len(self.server)):
            self.server.write(slot, self.cipher.encrypt(dummy, slot))
        self.server.reset_statistics()
        # Hashes are stored by the server; only the root is trusted state.
        self.hashes: list[bytes] = []
        self.root = _EMPTY_HASH
        if verify:
            self.hashes = [_EMPTY_HASH] * self.buckets
            for node in reversed(range(self.buckets)):
                first = node * self.z
                self.hashes[node] = self._node_hash(
                    node, self.server.slots[first:first + self.z])
            self.root = self.hashes[0]

    @property
    def client_map_entries(self) -> int:
        """Position-map entries held on the client, across all recursion."""
        if isinstance(self.positions, RecursivePositionMap):
            return self.positions.oram.client_map_entries
        return self.n

    def path(self, leaf: int) -> list[int]:
        """Bucket indices from the root (heap index 0) down to ``leaf``."""
        node = self.leaves - 1 + leaf
        nodes = [node]
        while node:
            node = (node - 1) // 2
            nodes.append(node)
        return nodes[::-1]

    def _encode(self, ident: int, leaf: int, data: bytes) -> bytes:
        return _HEADER.pack(ident, leaf) + data

    def _node_hash(self, node: int, blobs: list[bytes]) -> bytes:
        left, right = 2 * node + 1, 2 * node + 2
        digest = hashlib.sha256()
        digest.update(b"".join(blobs))
        for child in (left, right):
            digest.update(self.hashes[child] if child < self.buckets
                          else _EMPTY_HASH)
        return digest.digest()

    def _read_path(self, nodes: list[int]) -> None:
        raw: list[list[bytes]] = []
        for node in nodes:
            raw.append([self.server.read(node * self.z + i)
                        for i in range(self.z)])
        if self.verify:
            # Recompute hashes bottom-up, using the server's sibling hashes.
            expected = _EMPTY_HASH
            for depth in reversed(range(len(nodes))):
                node = nodes[depth]
                children = [
                    self.hashes[c] if c < self.buckets else _EMPTY_HASH
                    for c in (2 * node + 1, 2 * node + 2)
                ]
                if depth + 1 < len(nodes):
                    children[nodes[depth + 1] - (2 * node + 1)] = expected
                expected = hashlib.sha256(
                    b"".join(raw[depth]) + b"".join(children)).digest()
            if expected != self.root:
                raise IntegrityError("Merkle root mismatch")
        # Decrypt everything before touching the stash so failures are atomic.
        plain = [
            self.cipher.decrypt(blob, node * self.z + i)
            for node, bucket in zip(nodes, raw)
            for i, blob in enumerate(bucket)
        ]
        for item in plain:
            ident, leaf = _HEADER.unpack_from(item)
            if ident != _DUMMY:
                self.stash[ident] = (leaf, item[_HEADER.size:])

    def _write_path(self, leaf: int, nodes: list[int]) -> None:
        # deepest[d] lists blocks whose own path shares exactly d edges with ours
        deepest: list[list[int]] = [[] for _ in nodes]
        for ident, (other, _) in self.stash.items():
            deepest[self.height - (leaf ^ other).bit_length()].append(ident)
        eligible: list[int] = []
        for depth in reversed(range(len(nodes))):
            eligible.extend(deepest[depth])
            node = nodes[depth]
            blobs = []
            for i in range(self.z):
                if eligible:
                    ident = eligible.pop()
                    other, data = self.stash.pop(ident)
                    plain = self._encode(ident, other, data)
                else:
                    plain = self._encode(_DUMMY, 0, bytes(self.block_size))
                slot = node * self.z + i
                blob = self.cipher.encrypt(plain, slot)
                self.server.write(slot, blob)
                blobs.append(blob)
            if self.verify:
                self.hashes[node] = self._node_hash(node, blobs)
        if self.verify:
            self.root = self.hashes[0]

    def access(self, address: int, update: Update | None = None) -> bytes:
        self._check(address)
        fresh = self.rng.randrange(self.leaves)
        stored = self.positions.exchange(address, fresh)
        leaf = self.rng.randrange(self.leaves) if stored is None else stored
        if not self.remap and stored is not None:
            self.positions.exchange(address, leaf)
            fresh = leaf
        self.leaf_history.append(leaf)
        nodes = self.path(leaf)
        self._read_path(nodes)
        _, old = self.stash.get(address, (0, bytes(self.block_size)))
        new = old if update is None else self._pad(update(old))
        self.stash[address] = (fresh, new)
        self._write_path(leaf, nodes)
        self.stash_history.append(len(self.stash))
        return old
