"""Binary Merkle tree with authentication paths and position-bound hashing."""
from __future__ import annotations

from .hashing import node_hash


class MerkleTree:
    """Complete binary tree over a power-of-two number of leaves."""

    def __init__(self, leaves: list[bytes], pub_seed: bytes) -> None:
        n = len(leaves)
        if n == 0 or n & (n - 1):
            raise ValueError("number of leaves must be a power of two")
        self.pub_seed = pub_seed
        self.levels: list[list[bytes]] = [list(leaves)]
        level = 0
        while len(self.levels[-1]) > 1:
            cur = self.levels[-1]
            self.levels.append([node_hash(cur[i], cur[i + 1], pub_seed, level + 1, i // 2)
                                for i in range(0, len(cur), 2)])
            level += 1

    @property
    def height(self) -> int:
        return len(self.levels) - 1

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    def auth_path(self, index: int) -> list[bytes]:
        """Sibling hashes from leaf level up to (excluding) the root."""
        if not 0 <= index < len(self.levels[0]):
            raise IndexError(index)
        path = []
        for level in range(self.height):
            path.append(self.levels[level][index ^ 1])
            index >>= 1
        return path


def root_from_path(leaf: bytes, index: int, path: list[bytes], pub_seed: bytes) -> bytes:
    """Recompute the root from a leaf and its authentication path."""
    node = leaf
    for level, sibling in enumerate(path):
        if index & 1:
            node = node_hash(sibling, node, pub_seed, level + 1, index >> 1)
        else:
            node = node_hash(node, sibling, pub_seed, level + 1, index >> 1)
        index >>= 1
    return node


def verify_path(leaf: bytes, index: int, path: list[bytes], root: bytes, pub_seed: bytes) -> bool:
    """Check that ``leaf`` sits at ``index`` under ``root``."""
    return root_from_path(leaf, index, path, pub_seed) == root
