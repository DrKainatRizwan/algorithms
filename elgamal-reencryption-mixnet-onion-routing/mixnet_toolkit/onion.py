"""Layered (onion) encryption with hybrid ElGamal and a hash-based stream cipher."""
from __future__ import annotations

import hashlib
import hmac
import random
from dataclasses import dataclass
from typing import Sequence

from .groups import Group

_FINAL = 0xFF


def _keystream(key: bytes, n: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(key + counter.to_bytes(4, "big")).digest()
        counter += 1
    return bytes(out[:n])


def _seal(group: Group, h: int, payload: bytes, rng: random.Random) -> bytes:
    """Hybrid ElGamal: ephemeral DH + keystream + HMAC tag."""
    k = group.random_exponent(rng)
    eph = group.exp(group.g, k)
    key = hashlib.sha256(group.exp(h, k).to_bytes(32, "big")).digest()
    body = bytes(a ^ b for a, b in zip(payload, _keystream(key, len(payload))))
    tag = hmac.new(key, body, hashlib.sha256).digest()
    return eph.to_bytes(32, "big") + tag + body


def _open(group: Group, x: int, blob: bytes) -> bytes:
    if len(blob) < 64:
        raise ValueError("truncated onion")
    eph = int.from_bytes(blob[:32], "big")
    tag, body = blob[32:64], blob[64:]
    if not group.contains(eph):
        raise ValueError("invalid ephemeral key")
    key = hashlib.sha256(group.exp(eph, x).to_bytes(32, "big")).digest()
    if not hmac.compare_digest(tag, hmac.new(key, body, hashlib.sha256).digest()):
        raise ValueError("authentication failed")
    return bytes(a ^ b for a, b in zip(body, _keystream(key, len(body))))


def build_onion(group: Group, route: Sequence[int], message: bytes, rng: random.Random,
                recipient: int = 0) -> bytes:
    """Wrap ``message`` for the public keys in ``route`` (first element = first hop)."""
    if not 0 < len(route) < 250:
        raise ValueError("bad route length")
    payload = bytes([_FINAL]) + recipient.to_bytes(2, "big") + message
    for idx in range(len(route) - 1, -1, -1):
        payload = bytes([idx]) + _seal(group, route[idx], payload, rng)
    return payload


@dataclass
class Peeled:
    final: bool
    inner: bytes
    recipient: int = 0


def peel(group: Group, x: int, onion: bytes) -> Peeled:
    """Remove one layer with the hop's secret key."""
    inner = _open(group, x, onion[1:])
    if inner[0] == _FINAL:
        return Peeled(True, inner[3:], int.from_bytes(inner[1:3], "big"))
    return Peeled(False, inner)


class MixNode:
    """A batching mix: collects onions, peels one layer, shuffles, then flushes."""

    def __init__(self, group: Group, x: int, rng: random.Random, threshold: int = 8) -> None:
        self.group, self.x, self.rng, self.threshold = group, x, rng, threshold
        self.pool: list[bytes] = []
        self.seen: set[bytes] = set()
        self.dropped = 0

    def receive(self, onion: bytes) -> list[bytes] | None:
        """Queue an onion; return a flushed batch once the threshold is reached."""
        if onion in self.seen:  # replay protection
            self.dropped += 1
            return None
        self.seen.add(onion)
        self.pool.append(onion)
        return self.flush() if len(self.pool) >= self.threshold else None

    def flush(self) -> list[bytes]:
        out = []
        for o in self.pool:
            try:
                out.append(peel(self.group, self.x, o).inner)
            except ValueError:
                self.dropped += 1
        self.pool = []
        self.rng.shuffle(out)
        return out
