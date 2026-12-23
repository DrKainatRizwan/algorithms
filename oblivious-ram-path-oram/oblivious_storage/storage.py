"""Untrusted block server and the client-side cipher protecting its contents.

The server is honest-but-curious by default: it stores opaque byte strings and
records every slot it is asked to touch. That record (the *access pattern*) is
exactly what an oblivious RAM is designed to make uninformative.
"""

from __future__ import annotations

import hashlib
import hmac


class IntegrityError(Exception):
    """Raised when data returned by the server fails authentication."""


class BlockCipher:
    """Randomised authenticated encryption built from SHAKE-256 and HMAC.

    Every call to :meth:`encrypt` uses a fresh nonce, so re-encrypting the same
    plaintext yields an unrelated ciphertext. The optional ``context`` is
    authenticated but not stored; it binds a ciphertext to its slot.

    This is a teaching construction and not a replacement for a vetted AEAD.
    """

    NONCE = 12
    TAG = 16

    def __init__(self, key: bytes) -> None:
        if len(key) < 16:
            raise ValueError("key must be at least 16 bytes")
        self._enc_key = hashlib.sha256(b"enc" + key).digest()
        self._mac_key = hashlib.sha256(b"mac" + key).digest()
        self._counter = 0

    def _xor_stream(self, nonce: bytes, data: bytes) -> bytes:
        stream = hashlib.shake_256(self._enc_key + nonce).digest(len(data))
        mixed = int.from_bytes(data, "big") ^ int.from_bytes(stream, "big")
        return mixed.to_bytes(len(data), "big")

    def _tag(self, context: int, body: bytes) -> bytes:
        message = context.to_bytes(8, "big") + body
        return hmac.digest(self._mac_key, message, "sha256")[: self.TAG]

    def encrypt(self, plaintext: bytes, context: int = 0) -> bytes:
        """Return ``nonce || ciphertext || tag``."""
        self._counter += 1
        nonce = self._counter.to_bytes(self.NONCE, "big")
        body = nonce + self._xor_stream(nonce, plaintext)
        return body + self._tag(context, body)

    def decrypt(self, blob: bytes, context: int = 0) -> bytes:
        """Authenticate and decrypt, raising :class:`IntegrityError` on failure."""
        body, tag = blob[: -self.TAG], blob[-self.TAG :]
        if not hmac.compare_digest(tag, self._tag(context, body)):
            raise IntegrityError(f"authentication failed for context {context}")
        return self._xor_stream(body[: self.NONCE], body[self.NONCE :])


class UntrustedServer:
    """A flat array of slots that logs every request it receives."""

    def __init__(self, size: int, record_trace: bool = True) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        self.slots: list[bytes] = [b""] * size
        self.record_trace = record_trace
        self.trace: list[tuple[str, int]] = []
        self.reads = 0
        self.writes = 0
        self.bytes_moved = 0

    def __len__(self) -> int:
        return len(self.slots)

    def read(self, index: int) -> bytes:
        """Return the blob at ``index`` and log the request."""
        self.reads += 1
        blob = self.slots[index]
        self.bytes_moved += len(blob)
        if self.record_trace:
            self.trace.append(("R", index))
        return blob

    def write(self, index: int, blob: bytes) -> None:
        """Store ``blob`` at ``index`` and log the request."""
        self.writes += 1
        self.bytes_moved += len(blob)
        self.slots[index] = blob
        if self.record_trace:
            self.trace.append(("W", index))

    def reset_statistics(self) -> None:
        """Clear the trace and counters, typically after initialisation."""
        self.trace.clear()
        self.reads = self.writes = self.bytes_moved = 0
