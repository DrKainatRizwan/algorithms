"""Victim services that leak information, used as attack targets."""
from __future__ import annotations

import random
from typing import Optional

from .modes import (PaddingError, cbc_decrypt, cbc_decrypt_raw, cbc_encrypt,
                    ecb_encrypt, pkcs7_unpad)


class PaddingOracle:
    """A CBC decryption endpoint that reveals only whether padding is valid."""

    def __init__(self, key: bytes) -> None:
        self._key = key
        self.queries = 0

    def encrypt(self, iv: bytes, pt: bytes) -> bytes:
        return cbc_encrypt(self._key, iv, pt)

    def valid(self, iv: bytes, ct: bytes) -> bool:
        self.queries += 1
        try:
            cbc_decrypt(self._key, iv, ct)
            return True
        except PaddingError:
            return False


class TimingPaddingOracle(PaddingOracle):
    """Padding oracle exposed through a simulated, noisy timing channel.

    Valid padding takes ``extra`` additional time units; measurement noise is
    Gaussian. Callers see only the latency, never the boolean.
    """

    def __init__(self, key: bytes, base: float = 100.0, extra: float = 30.0,
                 noise: float = 3.0, seed: int = 0) -> None:
        super().__init__(key)
        self.base, self.extra, self.noise = base, extra, noise
        self._rng = random.Random(seed)

    def latency(self, iv: bytes, ct: bytes) -> float:
        ok = super().valid(iv, ct)
        return self.base + (self.extra if ok else 0.0) + self._rng.gauss(0, self.noise)


class ECBAppender:
    """Encrypts ``attacker || secret`` under ECB with a fixed key."""

    def __init__(self, key: bytes, secret: bytes, prefix: bytes = b"") -> None:
        self._key, self._secret, self._prefix = key, secret, prefix
        self.queries = 0

    def encrypt(self, attacker: bytes) -> bytes:
        self.queries += 1
        return ecb_encrypt(self._key, self._prefix + attacker + self._secret)


class CookieService:
    """Issues CBC-encrypted cookies and parses them without integrity checks."""

    def __init__(self, key: bytes, iv: bytes) -> None:
        self._key, self._iv = key, iv

    def issue(self, username: bytes) -> bytes:
        clean = username.replace(b";", b"?").replace(b"=", b"?")
        return cbc_encrypt(self._key, self._iv,
                           b"comment1=cooking%20MCs;userdata=" + clean +
                           b";comment2=%20like%20a%20pound%20of%20bacon")

    def is_admin(self, ct: bytes) -> bool:
        try:
            pt = cbc_decrypt_raw(self._key, self._iv, ct)
            pt = pkcs7_unpad(pt)
        except PaddingError:
            return False
        return b";admin=true;" in pt


class CTRStore:
    """Encrypts many records under one key and a *reused* nonce (a bug)."""

    def __init__(self, key: bytes, nonce: bytes) -> None:
        self._key, self._nonce = key, nonce

    def encrypt(self, pt: bytes) -> bytes:
        from .modes import ctr_crypt
        return ctr_crypt(self._key, self._nonce, pt)

    def edit(self, ct: bytes, offset: int, new: bytes) -> bytes:
        """Classic 'seek and edit' API: re-encrypts the whole record."""
        from .modes import ctr_crypt
        pt = bytearray(ctr_crypt(self._key, self._nonce, ct))
        pt[offset:offset + len(new)] = new
        return ctr_crypt(self._key, self._nonce, bytes(pt))
