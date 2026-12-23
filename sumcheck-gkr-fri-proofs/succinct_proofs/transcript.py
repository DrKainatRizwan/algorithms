"""Fiat-Shamir transcript and Merkle vector commitments over SHA-256."""

from __future__ import annotations

import hashlib
from typing import Sequence

from .field import is_power_of_two


class VerificationError(Exception):
    """Raised by a verifier when a proof is rejected."""


def encode_ints(values: Sequence[int]) -> bytes:
    """Unambiguous, length-prefixed encoding of non-negative integers."""
    parts = [len(values).to_bytes(8, "big")]
    for v in values:
        raw = v.to_bytes((v.bit_length() + 7) // 8, "big")
        parts.append(len(raw).to_bytes(4, "big") + raw)
    return b"".join(parts)


class Transcript:
    """A hash chain that turns public-coin protocols into non-interactive ones.

    Every prover message is absorbed before the challenge that depends on it
    is squeezed, which is what makes the strong Fiat-Shamir transform sound.
    """

    def __init__(self, label: str) -> None:
        self._state = hashlib.sha256(label.encode()).digest()

    def absorb(self, label: str, data: bytes) -> None:
        """Mix a labelled, length-delimited message into the state."""
        h = hashlib.sha256(self._state)
        for piece in (label.encode(), data):
            h.update(len(piece).to_bytes(8, "big") + piece)
        self._state = h.digest()

    def absorb_ints(self, label: str, values: Sequence[int]) -> None:
        self.absorb(label, encode_ints(values))

    def challenge(self, bound: int) -> int:
        """Uniform integer in ``[0, bound)`` by rejection sampling."""
        bits = max(1, (bound - 1).bit_length())
        if bits > 256:
            raise ValueError("bound too large")
        while True:
            self.absorb("squeeze", b"")
            candidate = int.from_bytes(self._state, "big") >> (256 - bits)
            if candidate < bound:
                return candidate


def _leaf(values: Sequence[int]) -> bytes:
    return hashlib.sha256(b"\x00" + encode_ints(values)).digest()


def _node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


class MerkleTree:
    """Binary Merkle tree whose leaves are short tuples of field elements."""

    def __init__(self, leaves: Sequence[Sequence[int]]) -> None:
        if not is_power_of_two(len(leaves)):
            raise ValueError("number of leaves must be a power of two")
        self.levels = [[_leaf(v) for v in leaves]]
        while len(self.levels[-1]) > 1:
            below = self.levels[-1]
            self.levels.append(
                [_node(below[i], below[i + 1]) for i in range(0, len(below), 2)]
            )

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    def path(self, index: int) -> list[bytes]:
        """Sibling hashes from the leaf at ``index`` up to the root."""
        out = []
        for level in self.levels[:-1]:
            out.append(level[index ^ 1])
            index >>= 1
        return out

    @staticmethod
    def verify(root: bytes, size: int, index: int, leaf: Sequence[int],
               path: Sequence[bytes]) -> bool:
        """Check an authentication path for a tree with ``size`` leaves."""
        if not 0 <= index < size or len(path) != size.bit_length() - 1:
            return False
        digest = _leaf(leaf)
        for sibling in path:
            digest = _node(sibling, digest) if index & 1 else _node(digest, sibling)
            index >>= 1
        return digest == root
