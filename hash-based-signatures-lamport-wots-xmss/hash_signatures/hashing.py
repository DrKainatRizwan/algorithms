"""Hash primitives with domain separation used by every scheme in the package."""
from __future__ import annotations

import hashlib
import struct

N = 32  # security parameter in bytes (SHA-256 output)

_TAG_PRF = b"\x00"
_TAG_CHAIN = b"\x01"
_TAG_NODE = b"\x02"
_TAG_LEAF = b"\x03"
_TAG_MSG = b"\x04"
_TAG_LAMPORT = b"\x05"


def sha256(*parts: bytes) -> bytes:
    """SHA-256 over the concatenation of ``parts``."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


def encode_addr(*fields: int) -> bytes:
    """Encode an address tuple (layer, tree, leaf, chain, ...) as fixed-width bytes."""
    return b"".join(struct.pack(">Q", f) for f in fields)


def prf(seed: bytes, *addr: int) -> bytes:
    """Pseudo-random function deriving a secret value from ``seed`` and an address."""
    return sha256(_TAG_PRF, seed, encode_addr(*addr))


def chain_step(value: bytes, pub_seed: bytes, addr: tuple[int, ...], step: int) -> bytes:
    """One keyed iteration of a Winternitz chain (position ``step`` -> ``step+1``)."""
    return sha256(_TAG_CHAIN, pub_seed, encode_addr(*addr, step), value)


def node_hash(left: bytes, right: bytes, pub_seed: bytes, level: int, index: int) -> bytes:
    """Internal Merkle node hash, bound to its position to prevent subtree swapping."""
    return sha256(_TAG_NODE, pub_seed, encode_addr(level, index), left, right)


def leaf_hash(data: bytes, pub_seed: bytes, index: int) -> bytes:
    """Leaf compression of a one-time public key."""
    return sha256(_TAG_LEAF, pub_seed, encode_addr(index), data)


def message_digest(message: bytes) -> bytes:
    """Digest of the signed message."""
    return sha256(_TAG_MSG, message)


def lamport_hash(data: bytes) -> bytes:
    """One-way function for Lamport keys."""
    return sha256(_TAG_LAMPORT, data)


def bytes_to_bits(data: bytes) -> list[int]:
    """Big-endian bit expansion of ``data``."""
    return [(b >> (7 - i)) & 1 for b in data for i in range(8)]
