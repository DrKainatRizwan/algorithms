import numpy as np
import pytest

from goppa_mceliece import GF2m, PolyRing
from goppa_mceliece.linalg import inverse, matmul, nullspace, random_invertible, rank


def test_field_axioms_exhaustive():
    f = GF2m(5)
    a = np.arange(f.order)
    b, c = a[:, None], 7
    assert np.array_equal(f.mul(a, b), f.mul(b, a))
    assert np.array_equal(f.mul(a ^ b, c), f.mul(a, c) ^ f.mul(b, c))
    assert np.all(f.mul(a[1:], f.inv(a[1:])) == 1)
    assert np.array_equal(f.mul(f.sqrt(a), f.sqrt(a)), a)
    with pytest.raises(ZeroDivisionError):
        f.inv(0)


def test_polynomial_division_and_inverse():
    ring = PolyRing(GF2m(6))
    rng = np.random.default_rng(1)
    g = ring.random_irreducible(5, rng)
    for _ in range(30):
        a = ring.poly(rng.integers(0, 64, size=9))
        b = ring.poly(rng.integers(0, 64, size=4))
        if not len(b):
            continue
        q, r = ring.divmod(a, b)
        assert np.array_equal(ring.add(ring.mul(q, b), r), a)
        assert ring.degree(r) < ring.degree(b)
        inv = ring.inverse_mod(b, g)
        assert np.array_equal(ring.mod(ring.mul(b, inv), g), [1])


def test_irreducibility_matches_brute_force():
    field = GF2m(2)
    ring = PolyRing(field)
    monic = lambda d: [
        ring.poly([(v >> (2 * i)) & 3 for i in range(d)] + [1]) for v in range(4**d)
    ]
    for degree in (2, 3, 4):
        products = {
            tuple(ring.mul(a, b))
            for d in range(1, degree // 2 + 1)
            for a in monic(d)
            for b in monic(degree - d)
        }
        for f in monic(degree):
            assert ring.is_irreducible(f) == (tuple(f) not in products)


def test_gf2_inverse_and_nullspace():
    rng = np.random.default_rng(2)
    a, a_inv = random_invertible(20, rng)
    assert np.array_equal(matmul(a, a_inv), np.eye(20))
    m = rng.integers(0, 2, size=(8, 20), dtype=np.uint8)
    basis = nullspace(m)
    assert len(basis) == 20 - rank(m)
    assert rank(basis) == len(basis)
    assert not matmul(m, basis.T).any()
    with pytest.raises(ValueError):
        inverse(np.zeros((3, 3), dtype=np.uint8))
