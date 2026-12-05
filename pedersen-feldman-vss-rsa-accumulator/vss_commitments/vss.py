"""Shamir sharing with Feldman and Pedersen verifiable secret sharing."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .groups import SchnorrGroup
from .numtheory import mod_inverse


def eval_poly(coeffs: list[int], x: int, q: int) -> int:
    """Horner evaluation of sum coeffs[i] x^i mod q."""
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % q
    return acc


def lagrange_at_zero(xs: list[int], q: int) -> list[int]:
    """Lagrange coefficients l_i(0) for interpolation points xs."""
    out = []
    for i, xi in enumerate(xs):
        num, den = 1, 1
        for j, xj in enumerate(xs):
            if i != j:
                num = num * (-xj) % q
                den = den * (xi - xj) % q
        out.append(num * mod_inverse(den, q) % q)
    return out


def reconstruct(shares: list[tuple[int, int]], q: int) -> int:
    """Recover f(0) from (x, f(x)) pairs."""
    xs = [s[0] for s in shares]
    if len(set(xs)) != len(xs):
        raise ValueError("duplicate share indices")
    return sum(l * y for l, (_, y) in zip(lagrange_at_zero(xs, q), shares)) % q


@dataclass
class FeldmanDeal:
    shares: list[tuple[int, int]]
    commitments: list[int]  # g^{a_j}


@dataclass
class PedersenDeal:
    shares: list[tuple[int, int, int]]  # (i, f(i), f'(i))
    commitments: list[int]  # g^{a_j} h^{b_j}


class Feldman:
    """Feldman VSS: commitments g^{a_j} are published; secret is only computationally hidden."""

    def __init__(self, group: SchnorrGroup, t: int, n: int):
        if not 1 <= t <= n:
            raise ValueError("need 1 <= t <= n")
        self.group, self.t, self.n = group, t, n

    def deal(self, secret: int, rng: random.Random) -> FeldmanDeal:
        G = self.group
        coeffs = [secret % G.q] + [rng.randrange(G.q) for _ in range(self.t - 1)]
        shares = [(i, eval_poly(coeffs, i, G.q)) for i in range(1, self.n + 1)]
        return FeldmanDeal(shares, [G.exp(G.g, a) for a in coeffs])

    def verify_share(self, share: tuple[int, int], commitments: list[int]) -> bool:
        G = self.group
        i, s = share
        rhs = 1
        for j, c in enumerate(commitments):
            rhs = G.mul(rhs, pow(c, pow(i, j, G.q), G.p))
        return G.exp(G.g, s) == rhs

    def reconstruct(self, shares: list[tuple[int, int]]) -> int:
        if len(shares) < self.t:
            raise ValueError("not enough shares")
        return reconstruct(shares[: self.t], self.group.q)


class PedersenVSS:
    """Pedersen VSS: perfectly hiding commitments g^{a_j} h^{b_j} to two polynomials."""

    def __init__(self, group: SchnorrGroup, t: int, n: int):
        if not 1 <= t <= n:
            raise ValueError("need 1 <= t <= n")
        self.group, self.t, self.n = group, t, n

    def deal(self, secret: int, rng: random.Random) -> PedersenDeal:
        G = self.group
        a = [secret % G.q] + [rng.randrange(G.q) for _ in range(self.t - 1)]
        b = [rng.randrange(G.q) for _ in range(self.t)]
        shares = [(i, eval_poly(a, i, G.q), eval_poly(b, i, G.q)) for i in range(1, self.n + 1)]
        comms = [G.mul(G.exp(G.g, x), G.exp(G.h, y)) for x, y in zip(a, b)]
        return PedersenDeal(shares, comms)

    def verify_share(self, share: tuple[int, int, int], commitments: list[int]) -> bool:
        G = self.group
        i, s, s2 = share
        rhs = 1
        for j, c in enumerate(commitments):
            rhs = G.mul(rhs, pow(c, pow(i, j, G.q), G.p))
        return G.mul(G.exp(G.g, s), G.exp(G.h, s2)) == rhs

    def reconstruct(self, shares: list[tuple[int, int, int]]) -> int:
        if len(shares) < self.t:
            raise ValueError("not enough shares")
        return reconstruct([(i, s) for i, s, _ in shares[: self.t]], self.group.q)
