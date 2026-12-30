"""secp256k1 group arithmetic, multi-scalar multiplication and BIP-340.

Points are held in Jacobian coordinates ``(X, Y, Z)`` with ``x = X/Z^2`` and
``y = Y/Z^3`` so that additions and doublings need no field inversion.  The
point at infinity has ``Z = 0``.
"""

from __future__ import annotations

import hashlib
import random
from typing import Sequence

P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

SYSTEM_RNG = random.SystemRandom()


class Point:
    """An immutable point of the secp256k1 group (cofactor one)."""

    __slots__ = ("X", "Y", "Z", "_affine")

    def __init__(self, X: int, Y: int, Z: int = 1) -> None:
        self.X, self.Y, self.Z = X, Y, Z
        self._affine: tuple[int, int] | None = None

    @property
    def is_infinity(self) -> bool:
        """True for the group identity."""
        return self.Z == 0

    def double(self) -> "Point":
        """Return ``2 * self``."""
        X, Y, Z = self.X, self.Y, self.Z
        if Z == 0 or Y == 0:
            return INFINITY
        yy = Y * Y % P
        s = 4 * X * yy % P
        m = 3 * X * X % P
        x3 = (m * m - 2 * s) % P
        y3 = (m * (s - x3) - 8 * yy * yy) % P
        return Point(x3, y3, 2 * Y * Z % P)

    def __add__(self, other: "Point") -> "Point":
        if self.Z == 0:
            return other
        if other.Z == 0:
            return self
        z1z1 = self.Z * self.Z % P
        z2z2 = other.Z * other.Z % P
        u1 = self.X * z2z2 % P
        u2 = other.X * z1z1 % P
        s1 = self.Y * z2z2 * other.Z % P
        s2 = other.Y * z1z1 * self.Z % P
        h = (u2 - u1) % P
        r = (s2 - s1) % P
        if h == 0:
            return self.double() if r == 0 else INFINITY
        hh = h * h % P
        hhh = h * hh % P
        v = u1 * hh % P
        x3 = (r * r - hhh - 2 * v) % P
        y3 = (r * (v - x3) - s1 * hhh) % P
        return Point(x3, y3, self.Z * other.Z * h % P)

    def __neg__(self) -> "Point":
        return Point(self.X, -self.Y % P, self.Z)

    def __sub__(self, other: "Point") -> "Point":
        return self + (-other)

    def __rmul__(self, scalar: int) -> "Point":
        k = scalar % N
        if k == 0 or self.Z == 0:
            return INFINITY
        if self is G:
            return _fixed_base(k)
        table = [INFINITY, self]
        for _ in range(14):
            table.append(table[-1] + self)
        acc = INFINITY
        for shift in range((k.bit_length() - 1) // 4 * 4, -1, -4):
            acc = acc.double().double().double().double()
            acc = acc + table[(k >> shift) & 15]
        return acc

    def affine(self) -> tuple[int, int]:
        """Return affine ``(x, y)``; the identity has none."""
        if self.Z == 0:
            raise ValueError("the point at infinity has no affine form")
        if self._affine is None:
            zi = pow(self.Z, -1, P)
            zi2 = zi * zi % P
            self._affine = (self.X * zi2 % P, self.Y * zi2 * zi % P)
        return self._affine

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Point):
            return NotImplemented
        if self.Z == 0 or other.Z == 0:
            return self.Z == other.Z
        a, b = self.Z * self.Z % P, other.Z * other.Z % P
        return (self.X * b - other.X * a) % P == 0 and (
            self.Y * b * other.Z - other.Y * a * self.Z
        ) % P == 0

    def __hash__(self) -> int:
        return hash(None if self.Z == 0 else self.affine())

    def has_even_y(self) -> bool:
        """Parity test used by BIP-340 x-only keys."""
        return self.affine()[1] % 2 == 0

    def xonly(self) -> bytes:
        """32-byte x coordinate."""
        return self.affine()[0].to_bytes(32, "big")

    def encode(self) -> bytes:
        """33-byte compressed SEC1 encoding (all zeros for the identity)."""
        if self.Z == 0:
            return bytes(33)
        return bytes([2 if self.has_even_y() else 3]) + self.xonly()


INFINITY = Point(1, 1, 0)
G = Point(_GX, _GY)
_G_TABLE: list[list[Point]] = []


def _fixed_base(k: int) -> Point:
    """Multiply the generator using 64 precomputed radix-16 tables."""
    if not _G_TABLE:
        base = G
        for _ in range(64):
            row = [INFINITY, base]
            for _ in range(14):
                row.append(row[-1] + base)
            _G_TABLE.append(row)
            base = row[-1] + base
    acc = INFINITY
    for window in range(64):
        acc = acc + _G_TABLE[window][(k >> (4 * window)) & 15]
    return acc


def multi_scalar_mul(scalars: Sequence[int], points: Sequence[Point]) -> Point:
    """Compute ``sum k_i * P_i`` with Pippenger's bucket method."""
    if len(scalars) != len(points):
        raise ValueError("scalars and points differ in length")
    ks = [k % N for k in scalars]
    width = max(1, len(ks).bit_length() - 2)
    total = INFINITY
    for shift in range((255 // width) * width, -1, -width):
        for _ in range(width):
            total = total.double()
        buckets = [INFINITY] * (1 << width)
        for k, point in zip(ks, points):
            digit = (k >> shift) & ((1 << width) - 1)
            if digit:
                buckets[digit] = buckets[digit] + point
        running = window_sum = INFINITY
        for bucket in reversed(buckets[1:]):
            running = running + bucket
            window_sum = window_sum + running
        total = total + window_sum
    return total


def tagged_hash(tag: str, *parts: bytes) -> bytes:
    """BIP-340 domain-separated SHA-256."""
    prefix = hashlib.sha256(tag.encode()).digest()
    return hashlib.sha256(prefix + prefix + b"".join(parts)).digest()


def hash_to_scalar(tag: str, *parts: bytes) -> int:
    """Hash to an integer modulo the group order."""
    return int.from_bytes(tagged_hash(tag, *parts), "big") % N


def random_scalar(rng: random.Random = SYSTEM_RNG) -> int:
    """Uniform non-zero scalar."""
    return rng.randrange(1, N)


def parity_sign(point: Point) -> int:
    """``+1`` if ``point`` has even y, otherwise ``-1``."""
    return 1 if point.has_even_y() else -1


def challenge(R: Point, public: Point, message: bytes) -> int:
    """The BIP-340 Fiat-Shamir challenge ``H(R.x || P.x || m)``."""
    return hash_to_scalar("BIP0340/challenge", R.xonly(), public.xonly(), message)


def lift_x(x: int) -> Point | None:
    """Return the even-y point with abscissa ``x``, if one exists."""
    if not 0 <= x < P:
        return None
    rhs = (pow(x, 3, P) + 7) % P
    y = pow(rhs, (P + 1) // 4, P)
    if y * y % P != rhs:
        return None
    return Point(x, y if y % 2 == 0 else P - y)


def public_key(secret: int) -> bytes:
    """x-only public key of a secret scalar."""
    if not 0 < secret < N:
        raise ValueError("secret key out of range")
    return (secret * G).xonly()


def sign(secret: int, message: bytes, aux: bytes = bytes(32)) -> bytes:
    """Single-signer BIP-340 signature."""
    public_key(secret)  # range check
    point = secret * G
    d = secret if point.has_even_y() else N - secret
    mask = int.from_bytes(tagged_hash("BIP0340/aux", aux), "big")
    k = hash_to_scalar(
        "BIP0340/nonce", (d ^ mask).to_bytes(32, "big"), point.xonly(), message
    )
    if k == 0:
        raise ValueError("degenerate nonce")
    R = k * G
    if not R.has_even_y():
        k = N - k
    s = (k + challenge(R, point, message) * d) % N
    return R.xonly() + s.to_bytes(32, "big")


def _parse(public: bytes, signature: bytes) -> tuple[Point, Point, int] | None:
    """Decode ``(P, R, s)``; ``None`` for any malformed input."""
    if len(public) != 32 or len(signature) != 64:
        return None
    A = lift_x(int.from_bytes(public, "big"))
    R = lift_x(int.from_bytes(signature[:32], "big"))
    s = int.from_bytes(signature[32:], "big")
    if A is None or R is None or s >= N:
        return None
    return A, R, s


def verify(public: bytes, message: bytes, signature: bytes) -> bool:
    """BIP-340 verification: ``s*G == R + e*P`` with even-y ``R``."""
    parsed = _parse(public, signature)
    if parsed is None:
        return False
    A, R, s = parsed
    return s * G - challenge(R, A, message) * A == R


def batch_verify(
    items: Sequence[tuple[bytes, bytes, bytes]], rng: random.Random = SYSTEM_RNG
) -> bool:
    """Verify many ``(public, message, signature)`` triples in one equation.

    Random coefficients stop invalid signatures from cancelling each other.
    """
    scalars: list[int] = []
    points: list[Point] = []
    s_total = 0
    for index, (public, message, signature) in enumerate(items):
        parsed = _parse(public, signature)
        if parsed is None:
            return False
        A, R, s = parsed
        a = 1 if index == 0 else rng.randrange(1, 2**128)
        s_total = (s_total + a * s) % N
        scalars += [a, a * challenge(R, A, message) % N]
        points += [R, A]
    return multi_scalar_mul(scalars, points) == s_total * G
