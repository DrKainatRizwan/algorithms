"""Lamport one-time signatures (Lamport, 1979)."""
from __future__ import annotations

from dataclasses import dataclass

from .hashing import N, bytes_to_bits, lamport_hash, message_digest, prf, sha256

BITS = 8 * N


@dataclass
class LamportKeyPair:
    """One-time key pair; the secret key must sign at most one message.

    ``sk[b][i]`` is revealed iff bit ``i`` of the digest equals ``b``.
    """

    sk: list[list[bytes]]
    pk: list[list[bytes]]
    used: bool = False

    @classmethod
    def generate(cls, seed: bytes) -> "LamportKeyPair":
        """Deterministically derive a key pair from ``seed``."""
        sk = [[prf(seed, b, i) for i in range(BITS)] for b in (0, 1)]
        pk = [[lamport_hash(x) for x in row] for row in sk]
        return cls(sk, pk)

    def public_key_digest(self) -> bytes:
        """Compact 32-byte commitment to the 2*256 public hashes."""
        return sha256(*(h for row in self.pk for h in row))

    def sign(self, message: bytes, enforce_one_time: bool = True) -> list[bytes]:
        """Reveal one preimage per digest bit."""
        if enforce_one_time and self.used:
            raise RuntimeError("Lamport key already used; reuse leaks the secret key")
        self.used = True
        bits = bytes_to_bits(message_digest(message))
        return [self.sk[b][i] for i, b in enumerate(bits)]


def verify(pk: list[list[bytes]], message: bytes, signature: list[bytes]) -> bool:
    """Check every revealed preimage against the public hash of the matching bit."""
    if len(signature) != BITS:
        return False
    bits = bytes_to_bits(message_digest(message))
    return all(lamport_hash(s) == pk[b][i] for i, (b, s) in enumerate(zip(bits, signature)))


def signature_size() -> int:
    """Signature size in bytes."""
    return BITS * N


def public_key_size() -> int:
    """Public key size in bytes (uncompressed)."""
    return 2 * BITS * N
