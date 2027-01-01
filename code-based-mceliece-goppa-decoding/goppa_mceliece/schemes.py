"""McEliece encryption, Niederreiter encryption and a Niederreiter KEM."""

from __future__ import annotations

import hashlib
import hmac
from math import comb

import numpy as np

from .goppa import DecodingFailure, GoppaCode
from .linalg import matmul, random_error, random_invertible, rref


class McEliece:
    """Textbook McEliece with public generator ``G' = S G P``.

    This is one-way only: it is malleable and unsafe when a message is
    encrypted twice (see :mod:`goppa_mceliece.attacks`).
    """

    def __init__(self, m: int, t: int, rng: np.random.Generator) -> None:
        self.code = GoppaCode.random(m, t, rng)
        generator = self.code.generator
        self.k, self.n = generator.shape
        self.t = t
        scramble, self._scramble_inv = random_invertible(self.k, rng)
        self._perm = rng.permutation(self.n)
        self.public_key = matmul(scramble, generator)[:, self._perm]
        # Columns where G is the identity (the last 1 of each null-space row),
        # used to read the message back from a codeword.
        self._info = [int(np.flatnonzero(row)[-1]) for row in generator]

    def encrypt(self, message: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """``c = m G' + e`` with ``wt(e) = t``."""
        if message.shape != (self.k,):
            raise ValueError(f"message must have {self.k} bits")
        return matmul(message, self.public_key) ^ random_error(self.n, self.t, rng)

    def decrypt(self, ciphertext: np.ndarray) -> np.ndarray:
        """Undo the permutation, decode, then unscramble."""
        word = np.empty_like(ciphertext)
        word[self._perm] = ciphertext
        codeword = self.code.decode(word)
        return matmul(codeword[self._info], self._scramble_inv)


def rank_error(error: np.ndarray) -> int:
    """Index of a constant-weight word in the combinatorial number system."""
    return sum(comb(int(p), i) for i, p in enumerate(np.flatnonzero(error), 1))


def unrank_error(index: int, n: int, weight: int) -> np.ndarray:
    """Inverse of :func:`rank_error`; embeds integers into weight-``t`` words."""
    if not 0 <= index < comb(n, weight):
        raise ValueError("index out of range")
    error = np.zeros(n, dtype=np.uint8)
    position = n - 1
    for i in range(weight, 0, -1):
        while comb(position, i) > index:
            position -= 1
        error[position] = 1
        index -= comb(position, i)
        position -= 1
    return error


class Niederreiter:
    """The dual scheme: the plaintext is the error, the ciphertext a syndrome.

    The public key is the systematic parity check ``[I | T]``, so only ``T``
    (``r x k`` bits) needs publishing. The private support is reordered until
    that form exists.
    """

    def __init__(self, m: int, t: int, rng: np.random.Generator) -> None:
        code = GoppaCode.random(m, t, rng)
        r, n = code.parity_check.shape
        reduced, pivots = rref(code.parity_check, rng.permutation(n))
        if len(pivots) != r:
            # Extremely rare rank defect: draw a fresh code.
            self.__init__(m, t, rng)
            return
        others = np.setdiff1d(np.arange(n), pivots)
        order = np.concatenate([pivots, others])
        self.code = GoppaCode(code.field, code.support[order], code.g)
        self.public_key = reduced[:, order]
        self.n, self.r, self.t = n, r, t

    @property
    def public_key_bits(self) -> int:
        """Size of the non-identity block ``T``."""
        return self.r * (self.n - self.r)

    def encrypt(self, error: np.ndarray) -> np.ndarray:
        """Syndrome ``s = H e`` of a weight-``t`` plaintext."""
        if error.shape != (self.n,) or int(error.sum()) != self.t:
            raise ValueError(f"plaintext must have length n and weight {self.t}")
        return matmul(self.public_key, error)

    def decrypt(self, syndrome: np.ndarray) -> np.ndarray:
        """``(s, 0)`` has syndrome ``s``, so decoding it reveals ``e``."""
        word = np.zeros(self.n, dtype=np.uint8)
        word[: self.r] = syndrome
        error = self.code.decode_error(word)
        if int(error.sum()) != self.t:
            raise DecodingFailure("wrong error weight")
        return error


def _hash(tag: int, *parts: np.ndarray | bytes) -> bytes:
    h = hashlib.shake_256(bytes([tag]))
    for part in parts:
        data = part if isinstance(part, bytes) else np.packbits(part).tobytes()
        h.update(len(data).to_bytes(4, "big") + data)
    return h.digest(32)


class NiederreiterKEM:
    """Key encapsulation with plaintext confirmation and implicit rejection.

    Follows the shape of the Classic McEliece construction; it is a teaching
    implementation, not constant time and not wire compatible.
    """

    def __init__(self, m: int, t: int, rng: np.random.Generator) -> None:
        self.pke = Niederreiter(m, t, rng)
        self._reject_secret = rng.bytes(32)

    def encapsulate(
        self, rng: np.random.Generator
    ) -> tuple[tuple[np.ndarray, bytes], bytes]:
        """Return ``((syndrome, confirmation), shared_key)``."""
        error = random_error(self.pke.n, self.pke.t, rng)
        syndrome = self.pke.encrypt(error)
        confirm = _hash(2, error)
        return (syndrome, confirm), _hash(1, error, syndrome, confirm)

    def decapsulate(self, ciphertext: tuple[np.ndarray, bytes]) -> bytes:
        """Always returns a key; forged ciphertexts give an unrelated one."""
        syndrome, confirm = ciphertext
        try:
            error = self.pke.decrypt(syndrome)
            if hmac.compare_digest(_hash(2, error), confirm):
                return _hash(1, error, syndrome, confirm)
        except DecodingFailure:
            pass
        return _hash(0, self._reject_secret, syndrome, confirm)
