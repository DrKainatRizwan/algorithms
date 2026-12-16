"""AES block cipher (FIPS 197) implemented from scratch.

The S-box is derived from the multiplicative inverse in GF(2^8) followed by
the affine transform, rather than pasted as a table, so the module is
self-contained and checkable.
"""
from __future__ import annotations

from typing import List

BLOCK = 16


def xtime(a: int) -> int:
    """Multiply by x (i.e. 2) in GF(2^8) modulo x^8+x^4+x^3+x+1."""
    a <<= 1
    if a & 0x100:
        a ^= 0x11B
    return a & 0xFF


def gmul(a: int, b: int) -> int:
    """Multiply two elements of GF(2^8)."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = xtime(a)
        b >>= 1
    return r


def _build_sbox() -> tuple[List[int], List[int]]:
    inv = [0] * 256
    for a in range(1, 256):
        for b in range(1, 256):
            if gmul(a, b) == 1:
                inv[a] = b
                break
    sbox = [0] * 256
    for a in range(256):
        x = inv[a]
        s = x
        for k in range(1, 5):
            s ^= ((x << k) | (x >> (8 - k))) & 0xFF
        sbox[a] = s ^ 0x63
    inv_sbox = [0] * 256
    for i, v in enumerate(sbox):
        inv_sbox[v] = i
    return sbox, inv_sbox


SBOX, INV_SBOX = _build_sbox()
_MUL = {c: [gmul(c, x) for x in range(256)] for c in (2, 3, 9, 11, 13, 14)}


def expand_key(key: bytes) -> List[List[int]]:
    """Return the list of round keys (each 16 ints) for a 16/24/32-byte key."""
    if len(key) not in (16, 24, 32):
        raise ValueError("AES key must be 16, 24 or 32 bytes")
    nk = len(key) // 4
    rounds = nk + 6
    w: List[List[int]] = [list(key[4 * i:4 * i + 4]) for i in range(nk)]
    rcon = 1
    for i in range(nk, 4 * (rounds + 1)):
        t = list(w[i - 1])
        if i % nk == 0:
            t = t[1:] + t[:1]
            t = [SBOX[b] for b in t]
            t[0] ^= rcon
            rcon = xtime(rcon)
        elif nk > 6 and i % nk == 4:
            t = [SBOX[b] for b in t]
        w.append([a ^ b for a, b in zip(w[i - nk], t)])
    return [sum((w[4 * r + c] for c in range(4)), []) for r in range(rounds + 1)]


def _sub_shift(s: List[int], box: List[int], inverse: bool) -> List[int]:
    out = [0] * 16
    for c in range(4):
        for r in range(4):
            src_c = (c - r) % 4 if inverse else (c + r) % 4
            out[4 * c + r] = box[s[4 * src_c + r]]
    return out


def _mix(s: List[int], inverse: bool) -> List[int]:
    out = [0] * 16
    m = (14, 11, 13, 9) if inverse else (2, 3, 1, 1)
    for c in range(4):
        col = s[4 * c:4 * c + 4]
        for r in range(4):
            v = 0
            for k in range(4):
                coef = m[(k - r) % 4]
                v ^= col[k] if coef == 1 else _MUL[coef][col[k]]
            out[4 * c + r] = v
    return out


class AES:
    """AES with a fixed key; encrypts/decrypts single 16-byte blocks."""

    def __init__(self, key: bytes) -> None:
        self.round_keys = expand_key(bytes(key))
        self.rounds = len(self.round_keys) - 1

    def encrypt_block(self, block: bytes) -> bytes:
        if len(block) != BLOCK:
            raise ValueError("block must be 16 bytes")
        s = [b ^ k for b, k in zip(block, self.round_keys[0])]
        for r in range(1, self.rounds):
            s = _sub_shift(s, SBOX, False)
            s = _mix(s, False)
            s = [b ^ k for b, k in zip(s, self.round_keys[r])]
        s = _sub_shift(s, SBOX, False)
        s = [b ^ k for b, k in zip(s, self.round_keys[self.rounds])]
        return bytes(s)

    def decrypt_block(self, block: bytes) -> bytes:
        if len(block) != BLOCK:
            raise ValueError("block must be 16 bytes")
        s = [b ^ k for b, k in zip(block, self.round_keys[self.rounds])]
        for r in range(self.rounds - 1, 0, -1):
            s = _sub_shift(s, INV_SBOX, True)
            s = [b ^ k for b, k in zip(s, self.round_keys[r])]
            s = _mix(s, True)
        s = _sub_shift(s, INV_SBOX, True)
        s = [b ^ k for b, k in zip(s, self.round_keys[0])]
        return bytes(s)
