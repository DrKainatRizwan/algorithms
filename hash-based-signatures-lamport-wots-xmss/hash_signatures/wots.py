"""Winternitz one-time signature (WOTS+-style keyed chains) with checksum."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .hashing import N, chain_step, message_digest, prf, sha256


@dataclass(frozen=True)
class WotsParams:
    """Winternitz parameter ``w`` (a power of two up to 256)."""

    w: int = 16

    def __post_init__(self) -> None:
        if self.w not in (4, 16, 256):
            raise ValueError("w must be 4, 16 or 256")

    @property
    def lg_w(self) -> int:
        return int(math.log2(self.w))

    @property
    def len1(self) -> int:
        """Number of message digits."""
        return 8 * N // self.lg_w

    @property
    def len2(self) -> int:
        """Number of checksum digits."""
        max_sum = self.len1 * (self.w - 1)
        return int(math.floor(math.log(max_sum, self.w))) + 1 if max_sum else 1

    @property
    def length(self) -> int:
        return self.len1 + self.len2

    def signature_size(self) -> int:
        return self.length * N


def base_w(data: bytes, w: int, count: int) -> list[int]:
    """Split ``data`` into ``count`` base-``w`` digits, most significant first."""
    lg = int(math.log2(w))
    value = int.from_bytes(data, "big")
    total_bits = 8 * len(data)
    digits = []
    for i in range(count):
        shift = total_bits - lg * (i + 1)
        digits.append((value >> shift) & (w - 1) if shift >= 0 else 0)
    return digits


def checksum_digits(msg_digits: list[int], params: WotsParams) -> list[int]:
    """Checksum digits: sum of (w-1-d); blocks the 'advance a chain' forgery."""
    csum = sum(params.w - 1 - d for d in msg_digits)
    nbytes = (params.len2 * params.lg_w + 7) // 8
    csum <<= (8 * nbytes) - params.len2 * params.lg_w
    return base_w(csum.to_bytes(nbytes, "big"), params.w, params.len2)


def encode_message(message: bytes, params: WotsParams, use_checksum: bool = True) -> list[int]:
    """Digit vector (message digits plus optional checksum) for ``message``."""
    digits = base_w(message_digest(message), params.w, params.len1)
    if use_checksum:
        digits += checksum_digits(digits, params)
    return digits


def chain(value: bytes, start: int, steps: int, pub_seed: bytes, addr: tuple[int, ...]) -> bytes:
    """Apply ``steps`` chain iterations beginning at position ``start``."""
    for s in range(start, start + steps):
        value = chain_step(value, pub_seed, addr, s)
    return value


class Wots:
    """A single WOTS key pair addressed by ``addr`` and derived from a seed."""

    def __init__(self, sk_seed: bytes, pub_seed: bytes, addr: tuple[int, ...] = (0,),
                 params: WotsParams | None = None, use_checksum: bool = True) -> None:
        self.params = params or WotsParams()
        self.sk_seed, self.pub_seed, self.addr = sk_seed, pub_seed, addr
        self.use_checksum = use_checksum

    def _n_chains(self) -> int:
        return self.params.length if self.use_checksum else self.params.len1

    def _sk(self, i: int) -> bytes:
        return prf(self.sk_seed, *self.addr, i)

    def public_chain_ends(self) -> list[bytes]:
        """Tops of all chains."""
        w = self.params.w
        return [chain(self._sk(i), 0, w - 1, self.pub_seed, (*self.addr, i))
                for i in range(self._n_chains())]

    def public_key(self) -> bytes:
        """Compressed public key (hash of all chain ends)."""
        return sha256(*self.public_chain_ends())

    def sign(self, message: bytes) -> list[bytes]:
        digits = encode_message(message, self.params, self.use_checksum)
        return [chain(self._sk(i), 0, d, self.pub_seed, (*self.addr, i))
                for i, d in enumerate(digits)]


def public_key_from_signature(signature: list[bytes], message: bytes, pub_seed: bytes,
                              addr: tuple[int, ...] = (0,), params: WotsParams | None = None,
                              use_checksum: bool = True) -> bytes | None:
    """Complete every chain to the top and compress; equals the public key iff valid."""
    params = params or WotsParams()
    digits = encode_message(message, params, use_checksum)
    if len(signature) != len(digits):
        return None
    ends = [chain(sig, d, params.w - 1 - d, pub_seed, (*addr, i))
            for i, (sig, d) in enumerate(zip(signature, digits))]
    return sha256(*ends)


def verify(public_key: bytes, signature: list[bytes], message: bytes, pub_seed: bytes,
           addr: tuple[int, ...] = (0,), params: WotsParams | None = None,
           use_checksum: bool = True) -> bool:
    """Verify a WOTS signature against a compressed public key."""
    return public_key_from_signature(signature, message, pub_seed, addr, params,
                                     use_checksum) == public_key
