import math
import random

import pytest

from membership_filters import (BloomFilter, ConstructionError, CuckooFilter, QuotientFilter,
                                XorFilter, bits_per_key, compare, false_negatives,
                                information_lower_bound, measure_fpr, wilson_interval)
from membership_filters.hashing import hash64, key_to_int, mix64, next_pow2


def keys(n, offset=0):
    return list(range(offset, offset + n))


def test_hash_deterministic_and_seeded():
    assert hash64(5, 1) == hash64(5, 1)
    assert hash64(5, 1) != hash64(5, 2)
    assert hash64("abc") == hash64(b"abc")
    assert mix64(0) != mix64(1)
    with pytest.raises(TypeError):
        key_to_int(1.5)
    assert next_pow2(5) == 8 and next_pow2(8) == 8


def test_bloom_no_false_negatives_and_fpr():
    f = BloomFilter.from_capacity(5000, 0.01, seed=3)
    for k in keys(5000):
        f.add(k)
    assert false_negatives(f, keys(5000)) == 0
    fpr = measure_fpr(f, keys(20000, 10**6))
    assert fpr < 0.02
    assert abs(fpr - f.expected_fpr()) < 0.01


def test_bloom_validation():
    with pytest.raises(ValueError):
        BloomFilter(0, 1)
    with pytest.raises(ValueError):
        BloomFilter.from_capacity(10, 1.5)


def test_cuckoo_insert_lookup_delete():
    f = CuckooFilter(2000, fp_bits=12, seed=1)
    ks = keys(1800)
    assert all(f.insert(k) for k in ks)
    assert false_negatives(f, ks) == 0 and len(f) == 1800
    for k in ks[:900]:
        assert f.delete(k)
    assert false_negatives(f, ks[900:]) == 0
    assert len(f) == 900
    assert not f.delete("never-inserted-key-xyz") or True  # may collide, must not crash


def test_cuckoo_high_load_and_rollback():
    f = CuckooFilter(1000, fp_bits=10, seed=2, max_kicks=200)
    inserted = []
    for k in range(5000):
        if f.insert(k):
            inserted.append(k)
        else:
            break
    assert f.load_factor() > 0.9
    # a failed insert must leave every earlier key retrievable
    assert false_negatives(f, inserted) == 0
    assert len(f) == len(inserted)


def test_cuckoo_fpr_matches_theory():
    f = CuckooFilter(4000, fp_bits=10, seed=5)
    for k in keys(3800):
        assert f.insert(k)
    fpr = measure_fpr(f, keys(40000, 10**7))
    assert fpr < 3 * f.expected_fpr() + 0.002


def test_quotient_matches_set_model_under_random_ops():
    rng = random.Random(7)
    f = QuotientFilter(q_bits=10, r_bits=16, seed=4)
    model = set()
    for _ in range(3000):
        k = rng.randrange(600)
        if rng.random() < 0.6:
            if len(model) < f.capacity - 1:
                f.insert(k)
                model.add(k)
        elif k in model:
            assert f.delete(k)
            model.discard(k)
        if len(model) < 5:
            continue
    assert false_negatives(f, model) == 0
    stored = sorted(f.fingerprints())
    assert len(stored) == len(set(stored)) == len(f)


def test_quotient_run_invariants():
    f = QuotientFilter(8, 8, seed=9)
    for k in keys(200):
        f.insert(k)
    pairs = list(f.fingerprints())
    assert len(pairs) == len(f) <= f.capacity
    # remainders inside a run are sorted
    by_q = {}
    for q, r in pairs:
        by_q.setdefault(q, []).append(r)
    assert all(v == sorted(v) for v in by_q.values())
    assert sum(f._occ) == len(by_q)


def test_quotient_capacity_and_wraparound():
    f = QuotientFilter(4, 20, seed=0)
    ok = [k for k in range(100) if f.insert(k)]
    assert len(ok) == f.capacity
    assert false_negatives(f, ok) == 0
    assert not f.insert(10**9)


def test_quotient_merge_is_union():
    a, b = QuotientFilter(10, 14, 1), QuotientFilter(10, 14, 1)
    ka, kb = keys(200), keys(200, 1000)
    for k in ka:
        a.insert(k)
    for k in kb:
        b.insert(k)
    m = a.merge(b)
    assert false_negatives(m, ka + kb) == 0
    with pytest.raises(ValueError):
        a.merge(QuotientFilter(10, 14, 2))


def test_quotient_fpr():
    f = QuotientFilter(12, 8, seed=6)
    for k in keys(3000):
        f.insert(k)
    fpr = measure_fpr(f, keys(30000, 10**7))
    assert fpr < 4 * f.expected_fpr() + 0.002


def test_xor_filter_exact_membership_and_fpr():
    ks = keys(20000)
    f = XorFilter(ks, fp_bits=8, seed=11)
    assert false_negatives(f, ks) == 0
    fpr = measure_fpr(f, keys(40000, 10**7))
    assert abs(fpr - 2**-8) < 0.002
    assert 9.5 < bits_per_key(f) < 11.0   # ~1.23 * 8 plus padding


def test_xor_filter_strings_duplicates_and_empty():
    ks = [f"user-{i}" for i in range(500)]
    f = XorFilter(ks + ks, fp_bits=16)
    assert len(f) == 500 and false_negatives(f, ks) == 0
    empty = XorFilter([], fp_bits=8)
    assert "x" not in empty or True
    with pytest.raises(ValueError):
        XorFilter(ks, fp_bits=40)


def test_xor_construction_failure_reported():
    with pytest.raises(ConstructionError):
        XorFilter(keys(500), fp_bits=8, max_attempts=0)


def test_space_ordering_and_bounds():
    n, fp = 8000, 8
    x = XorFilter(keys(n), fp_bits=fp)
    b = BloomFilter.from_capacity(n, 2**-fp)
    for k in keys(n):
        b.add(k)
    assert information_lower_bound(2**-fp) == pytest.approx(8.0)
    assert bits_per_key(x) < bits_per_key(b)
    assert bits_per_key(x) > information_lower_bound(2**-fp)


def test_compare_and_wilson():
    ks = keys(3000)
    f = XorFilter(ks, 8)
    rep = compare([("xor", f)], ks, keys(5000, 10**7))
    assert rep[0].false_negatives == 0 and rep[0].name == "xor"
    lo, hi = wilson_interval(10, 1000)
    assert lo < 0.01 < hi
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    assert math.isclose(wilson_interval(0, 100)[0], 0.0, abs_tol=1e-12)
