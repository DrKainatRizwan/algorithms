"""Rivest-Shamir-Wagner time-lock puzzles with authenticated encryption."""

from __future__ import annotations

import hmac
import random
from dataclasses import dataclass

from . import numtheory as nt
from .groups import RSAGroup


@dataclass(frozen=True)
class TimeLockPuzzle:
    """Public puzzle; opening it requires ``delay`` sequential squarings."""

    modulus: int
    base: int
    delay: int
    ciphertext: bytes
    tag: bytes


def _keys(group: RSAGroup, y: int, base: int, delay: int) -> tuple[bytes, bytes]:
    material = nt.hash_bytes(
        b"timelock", group.describe(), group.encode(base), nt.int_to_bytes(delay),
        group.encode(y), length=64,
    )
    return material[:32], material[32:]


def _xor_stream(key: bytes, data: bytes) -> bytes:
    stream = nt.hash_bytes(b"stream", key, length=len(data))
    return bytes(a ^ b for a, b in zip(data, stream))


def create_puzzle(
    message: bytes, delay: int, bits: int, rng: random.Random
) -> TimeLockPuzzle:
    """Seal ``message`` quickly by reducing ``2^delay`` modulo ``phi(N)``."""
    group, phi = RSAGroup.generate(bits, rng)
    base = group.hash_to_element(rng.randbytes(32))
    y = group.power(base, pow(2, delay, phi))
    enc_key, mac_key = _keys(group, y, base, delay)
    ciphertext = _xor_stream(enc_key, message)
    tag = hmac.digest(mac_key, ciphertext, "sha256")
    return TimeLockPuzzle(group.modulus, base, delay, ciphertext, tag)


def solve_puzzle(puzzle: TimeLockPuzzle) -> bytes:
    """Open a puzzle by sequential squaring; raises if it was tampered with."""
    group = RSAGroup(puzzle.modulus)
    y = group.repeated_square(puzzle.base, puzzle.delay)
    enc_key, mac_key = _keys(group, y, puzzle.base, puzzle.delay)
    if not hmac.compare_digest(puzzle.tag, hmac.digest(mac_key, puzzle.ciphertext, "sha256")):
        raise ValueError("authentication failed")
    return _xor_stream(enc_key, puzzle.ciphertext)
