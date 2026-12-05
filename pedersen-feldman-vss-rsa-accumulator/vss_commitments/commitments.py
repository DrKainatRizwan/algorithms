"""Pedersen commitments (scalar and vector) with homomorphic operations."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .groups import SchnorrGroup
from .numtheory import hash_to_int


@dataclass(frozen=True)
class Commitment:
    value: int


class Pedersen:
    """C = g^m * h^r.  Perfectly hiding, computationally binding."""

    def __init__(self, group: SchnorrGroup):
        self.group = group

    def commit(self, m: int, r: int | None = None, rng: random.Random | None = None) -> tuple[Commitment, int]:
        """Return (commitment, randomness)."""
        G = self.group
        if r is None:
            r = G.rand_scalar(rng or random.Random())
        c = G.mul(G.exp(G.g, m), G.exp(G.h, r))
        return Commitment(c), r % G.q

    def verify(self, c: Commitment, m: int, r: int) -> bool:
        G = self.group
        return G.is_member(c.value) and c.value == G.mul(G.exp(G.g, m), G.exp(G.h, r))

    def add(self, a: Commitment, b: Commitment) -> Commitment:
        """Commit(m1+m2, r1+r2) from Commit(m1,r1) and Commit(m2,r2)."""
        return Commitment(self.group.mul(a.value, b.value))

    def scale(self, a: Commitment, k: int) -> Commitment:
        """Commit(k*m, k*r)."""
        return Commitment(self.group.exp(a.value, k))

    def equivocate(self, m: int, r: int, m2: int, trapdoor: int) -> int:
        """With trapdoor x = log_g(h) only: find r2 with Commit(m2, r2) == Commit(m, r)."""
        q = self.group.q
        from .numtheory import mod_inverse

        return (r + (m - m2) * mod_inverse(trapdoor, q)) % q


class VectorPedersen:
    """C = h^r * prod g_i^{m_i} with independently hashed generators."""

    def __init__(self, group: SchnorrGroup, n: int):
        self.group = group
        self.gens = [group._hash_to_subgroup(group.p, b"vec-%d" % i) for i in range(n)]

    def commit(self, msgs: list[int], rng: random.Random) -> tuple[Commitment, int]:
        G = self.group
        if len(msgs) > len(self.gens):
            raise ValueError("vector too long")
        r = G.rand_scalar(rng)
        c = G.exp(G.h, r)
        for g_i, m in zip(self.gens, msgs):
            c = G.mul(c, G.exp(g_i, m))
        return Commitment(c), r

    def verify(self, c: Commitment, msgs: list[int], r: int) -> bool:
        G = self.group
        acc = G.exp(G.h, r)
        for g_i, m in zip(self.gens, msgs):
            acc = G.mul(acc, G.exp(g_i, m))
        return acc == c.value


def fiat_shamir_challenge(group: SchnorrGroup, *vals: int) -> int:
    data = b"|".join(str(v).encode() for v in vals)
    return hash_to_int(data) % group.q


def prove_opening_knowledge(ped: Pedersen, c: Commitment, m: int, r: int, rng: random.Random) -> tuple[int, int, int]:
    """Non-interactive proof of knowledge of (m, r) opening c. Returns (T, z_m, z_r)."""
    G = ped.group
    a, b = G.rand_scalar(rng), G.rand_scalar(rng)
    T = G.mul(G.exp(G.g, a), G.exp(G.h, b))
    e = fiat_shamir_challenge(G, G.g, G.h, c.value, T)
    return T, (a + e * m) % G.q, (b + e * r) % G.q


def verify_opening_knowledge(ped: Pedersen, c: Commitment, proof: tuple[int, int, int]) -> bool:
    G = ped.group
    T, zm, zr = proof
    e = fiat_shamir_challenge(G, G.g, G.h, c.value, T)
    lhs = G.mul(G.exp(G.g, zm), G.exp(G.h, zr))
    return lhs == G.mul(T, G.exp(c.value, e))
