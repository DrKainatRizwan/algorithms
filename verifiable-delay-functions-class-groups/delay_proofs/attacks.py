"""Forgeries that show why each design decision in the protocols matters."""

from __future__ import annotations

import math
import random
from typing import TypeVar

from . import numtheory as nt
from .groups import Group, RSAGroup
from .proofs import (
    CHALLENGE_BITS,
    PietrzakProof,
    WesolowskiProof,
    pietrzak_challenge,
    pietrzak_fold,
    pietrzak_rounds,
    wesolowski_challenge,
)

E = TypeVar("E")


def forge_with_order(
    group: Group[E], x: E, fake_y: E, delay: int, order: int
) -> WesolowskiProof[E] | None:
    """Prove a false Wesolowski statement when a multiple of the order is known.

    This is why the RSA factorisation must be destroyed after setup.  Returns
    ``None`` in the unlikely event that the challenge divides the order.
    """
    prime = wesolowski_challenge(group, x, fake_y, delay)
    if math.gcd(prime, order) != 1:
        return None
    target = group.mul(fake_y, group.inverse(group.power(x, pow(2, delay, prime))))
    return WesolowskiProof(group.power(target, pow(prime, -1, order)))


def forge_low_order(
    group: Group[E], x: E, delay: int, z: E, order: int, attempts: int | None = None
) -> tuple[E, PietrzakProof[E]] | None:
    """Make Pietrzak's verifier accept ``y * z`` where ``z`` has small ``order``.

    A midpoint multiplied by ``z^k`` changes the error exponent from ``e`` to
    ``e + k (r - 2^half) mod order``.  The challenge ``r`` depends on ``k``, so
    the cheater grinds over ``k`` until the error cancels.
    """
    attempts = order if attempts is None else attempts
    y = group.repeated_square(x, delay)
    fake_y = group.mul(y, z)
    cx, cy, t, error = x, fake_y, delay, 1
    midpoints: list[E] = []
    while t > 1:
        if t % 2:
            cx, t = group.square(cx), t - 1
        half = t // 2
        honest = group.repeated_square(cx, half)
        chosen, shift = honest, 0
        if error:
            for k in range(attempts):
                candidate = group.mul(honest, group.power(z, k))
                r = pietrzak_challenge(group, cx, cy, t, candidate)
                new_error = (error + k * (r - pow(2, half, order))) % order
                if new_error == 0:
                    chosen, shift = candidate, k
                    break
        if error:
            r = pietrzak_challenge(group, cx, cy, t, chosen)
            error = (error + shift * (r - pow(2, half, order))) % order
        midpoints.append(chosen)
        cx, cy = pietrzak_fold(group, cx, cy, t, chosen)
        t = half
    if group.repeated_square(cx, t) != cy:
        return None
    assert len(midpoints) == pietrzak_rounds(delay)
    return fake_y, PietrzakProof(tuple(midpoints))


def weak_challenge(group: Group[E], x: E, delay: int) -> int:
    """Flawed Fiat-Shamir: the output is left out of the hash."""
    return nt.hash_to_prime(
        b"weak", group.describe(), group.encode(x), nt.int_to_bytes(delay), bits=CHALLENGE_BITS
    )


def weak_verify(group: Group[E], x: E, y: E, delay: int, proof: WesolowskiProof[E]) -> bool:
    """Wesolowski verification using :func:`weak_challenge`."""
    prime = weak_challenge(group, x, delay)
    lhs = group.mul(group.power(proof.pi, prime), group.power(x, pow(2, delay, prime)))
    return lhs == y


def forge_weak_fiat_shamir(
    group: Group[E], x: E, delay: int, seed: bytes
) -> tuple[E, WesolowskiProof[E]]:
    """Choose the proof first and solve for the output, with no delay at all."""
    prime = weak_challenge(group, x, delay)
    pi = group.hash_to_element(seed)
    y = group.mul(group.power(pi, prime), group.power(x, pow(2, delay, prime)))
    return y, WesolowskiProof(pi)


def weak_rsa_instance(
    small_order: int, bits: int, rng: random.Random
) -> tuple[RSAGroup, int]:
    """Modulus with a planted element of odd prime order ``small_order``."""
    if small_order < 3 or not nt.is_probable_prime(small_order):
        raise ValueError("small_order must be an odd prime")
    p = nt.random_prime(bits // 2, rng, residue=1, modulus=2 * small_order)
    q = nt.random_prime(bits // 2, rng)
    group = RSAGroup(p * q)
    g = 1
    while g == 1:
        g = pow(rng.randrange(2, p - 1), (p - 1) // small_order, p)
    # CRT: equal to g modulo p and to 1 modulo q.
    z = (g * q * pow(q, -1, p) + p * pow(p, -1, q)) % group.modulus
    return group, group.canonical(z)
