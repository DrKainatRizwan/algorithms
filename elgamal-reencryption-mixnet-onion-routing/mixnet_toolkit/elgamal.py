"""ElGamal encryption, re-encryption, and distributed (threshold-style) decryption."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .groups import Group


@dataclass(frozen=True)
class Ciphertext:
    a: int  # g^k
    b: int  # m * h^k


@dataclass(frozen=True)
class KeyPair:
    group: Group
    x: int  # secret
    h: int  # public = g^x


def keygen(group: Group, rng: random.Random) -> KeyPair:
    x = group.random_exponent(rng)
    return KeyPair(group, x, group.exp(group.g, x))


def combine_public_keys(group: Group, shares: Sequence[int]) -> int:
    """Joint public key h = prod h_i (the matching secret is sum x_i)."""
    h = 1
    for s in shares:
        h = group.mul(h, s)
    return h


def encrypt_element(group: Group, h: int, m_elem: int, rng: random.Random,
                    k: int | None = None) -> Ciphertext:
    k = group.random_exponent(rng) if k is None else k
    return Ciphertext(group.exp(group.g, k), group.mul(m_elem, group.exp(h, k)))


def encrypt(group: Group, h: int, m: int, rng: random.Random) -> Ciphertext:
    return encrypt_element(group, h, group.encode(m), rng)


def decrypt_element(kp: KeyPair, c: Ciphertext) -> int:
    g = kp.group
    return g.mul(c.b, g.inv(g.exp(c.a, kp.x)))


def decrypt(kp: KeyPair, c: Ciphertext) -> int:
    return kp.group.decode(decrypt_element(kp, c))


def reencrypt(group: Group, h: int, c: Ciphertext, rng: random.Random | None = None,
              t: int | None = None) -> Ciphertext:
    """Multiply in a fresh encryption of 1; plaintext unchanged, ciphertext unlinkable."""
    if t is None:
        if rng is None:
            raise ValueError("need rng or explicit randomness")
        t = group.random_exponent(rng)
    return Ciphertext(group.mul(c.a, group.exp(group.g, t)), group.mul(c.b, group.exp(h, t)))


def multiply(group: Group, c1: Ciphertext, c2: Ciphertext) -> Ciphertext:
    """Homomorphic product: Enc(m1) * Enc(m2) = Enc(m1 m2)."""
    return Ciphertext(group.mul(c1.a, c2.a), group.mul(c1.b, c2.b))


@dataclass(frozen=True)
class DecryptionShare:
    value: int  # a^{x_i}
    commit_g: int
    commit_a: int
    response: int


def partial_decrypt(kp: KeyPair, c: Ciphertext, rng: random.Random) -> DecryptionShare:
    """Return a^{x_i} with a Chaum-Pedersen proof that log_g(h_i) = log_a(value)."""
    g = kp.group
    d = g.exp(c.a, kp.x)
    w = g.random_exponent(rng)
    t1, t2 = g.exp(g.g, w), g.exp(c.a, w)
    e = g.hash_to_exponent(g.g, kp.h, c.a, d, t1, t2)
    return DecryptionShare(d, t1, t2, (w + e * kp.x) % g.q)


def verify_share(group: Group, h_i: int, c: Ciphertext, s: DecryptionShare) -> bool:
    e = group.hash_to_exponent(group.g, h_i, c.a, s.value, s.commit_g, s.commit_a)
    ok1 = group.exp(group.g, s.response) == group.mul(s.commit_g, group.exp(h_i, e))
    ok2 = group.exp(c.a, s.response) == group.mul(s.commit_a, group.exp(s.value, e))
    return ok1 and ok2


def combine_shares(group: Group, c: Ciphertext, shares: Sequence[DecryptionShare]) -> int:
    """Recover the plaintext group element from all partial decryptions."""
    d = 1
    for s in shares:
        d = group.mul(d, s.value)
    return group.mul(c.b, group.inv(d))
