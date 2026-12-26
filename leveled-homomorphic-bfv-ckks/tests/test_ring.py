import numpy as np
import pytest

from leveled_he import RingContext, find_ntt_primes, find_primes_near
from leveled_he.ring import is_prime


def schoolbook(a, b, p):
    n = len(a)
    out = [0] * n
    for i in range(n):
        for j in range(n):
            sign = 1 if i + j < n else -1
            out[(i + j) % n] += sign * int(a[i]) * int(b[j])
    return [v % p for v in out]


def test_primes_are_ntt_friendly():
    primes = find_ntt_primes(64, 30, 3)
    assert len(set(primes)) == 3
    assert all(is_prime(p) and p % 128 == 1 and p < 2**30 for p in primes)
    assert not is_prime(561) and not is_prime(3215031751)


def test_ntt_roundtrip_and_product_match_schoolbook():
    ring = RingContext(32, find_ntt_primes(32, 31, 2))
    rng = np.random.default_rng(0)
    a, b = (np.stack([rng.integers(0, p, 32) for p in ring.primes])
            for _ in range(2))
    assert np.array_equal(ring.intt(ring.ntt(a)), a)
    product = ring.mul(a, b)
    for i, p in enumerate(ring.primes):
        assert product[i].tolist() == schoolbook(a[i], b[i], p)


def test_crt_roundtrip_of_signed_integers():
    ring = RingContext(16, find_ntt_primes(16, 30, 3))
    values = np.array([(-1) ** i * 3**i * 10**8 for i in range(16)], dtype=object)
    assert np.array_equal(ring.to_ints(ring.from_ints(values, 3)), values)


def test_automorphism_is_a_ring_homomorphism():
    ring = RingContext(32, find_ntt_primes(32, 30, 1))
    rng = np.random.default_rng(1)
    a, b = (rng.integers(0, ring.primes[0], (1, 32)) for _ in range(2))
    lhs = ring.automorphism(ring.mul(a, b), 3)
    rhs = ring.mul(ring.automorphism(a, 3), ring.automorphism(b, 3))
    assert np.array_equal(lhs, rhs)
    with pytest.raises(ValueError):
        ring.automorphism(a, 2)


def test_invalid_ring_parameters_rejected():
    with pytest.raises(ValueError):
        RingContext(24, [97])
    with pytest.raises(ValueError):
        RingContext(16, [101])


def test_primes_near_target_and_exact_division():
    primes = find_primes_near(32, 1 << 20, 3)
    assert all(is_prime(p) and p % 64 == 1 for p in primes)
    assert max(abs(p - (1 << 20)) for p in primes) < 2000
    ring = RingContext(32, find_ntt_primes(32, 30, 3))
    values = np.arange(-16, 16).astype(object) * 10**12
    out = ring.divide_by_last(ring.from_ints(values, 3))
    expected = [round(int(v) / ring.primes[2]) for v in values]
    assert ring.to_ints(out).tolist() == expected
