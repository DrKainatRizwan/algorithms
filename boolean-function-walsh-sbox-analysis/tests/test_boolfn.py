import numpy as np
import pytest

from boolfn_lab import *
from boolfn_lab.algebraic import algebraic_immunity, find_annihilator
from boolfn_lab.construct import majority
from boolfn_lab.properties import bent_nonlinearity_bound
from boolfn_lab.sbox import (component, is_apn, is_permutation, sbox_degree,
                             min_component_ai)
from boolfn_lab.transforms import (anf, from_anf, inverse_wht, wht_naive)


def test_wht_matches_naive():
    rng = np.random.default_rng(1)
    tt = rng.integers(0, 2, 64)
    v = 1 - 2 * tt
    assert np.array_equal(wht(v), wht_naive(v))


def test_inverse_wht_and_parseval():
    rng = np.random.default_rng(2)
    tt = rng.integers(0, 2, 256).astype(np.uint8)
    w = walsh_spectrum(tt)
    assert np.array_equal(inverse_wht(w), 1 - 2 * tt.astype(np.int64))
    assert int(np.sum(w * w)) == 256 ** 2


def test_anf_roundtrip_and_known_degree():
    rng = np.random.default_rng(3)
    tt = rng.integers(0, 2, 128).astype(np.uint8)
    assert np.array_equal(from_anf(anf(tt)), tt)
    # x0 x1 x2 + x3 has degree 3
    f = np.array([((x & 1) & (x >> 1 & 1) & (x >> 2 & 1)) ^ (x >> 3 & 1)
                  for x in range(16)], dtype=np.uint8)
    assert algebraic_degree(f) == 3


def test_bent_functions_have_flat_spectrum():
    for n in (2, 4, 6, 8):
        f = inner_product_bent(n)
        assert is_bent(f)
        assert nonlinearity(f) == bent_nonlinearity_bound(n)
        assert algebraic_degree(f) == 2


def test_maiorana_mcfarland_bent_and_dual():
    f = maiorana_mcfarland_bent(8, seed=5)
    assert is_bent(f)
    d = dual_bent(f)
    assert is_bent(d)
    assert np.array_equal(dual_bent(d), f)  # dual of dual is the original
    assert not is_balanced(f)
    assert algebraic_degree(f) <= 4  # Rothaus bound n/2


def test_bent_autocorrelation_ideal():
    f = inner_product_bent(6)
    assert absolute_indicator(f) == 0
    assert satisfies_pc(f, 6)


def test_majority_profile():
    f = majority(5)
    p = profile(f)
    assert p.balanced and p.degree == 4
    assert p.algebraic_immunity == 3  # optimal for n = 5: ceil(5/2)
    assert p.resiliency == 0


def test_resilient_construction_orders():
    for t in (1, 2):
        f = maiorana_mcfarland_resilient(r=5, s=4, t=t, seed=t)
        assert is_balanced(f)
        assert resiliency(f) >= t
        assert algebraic_degree(f) <= 9 - t - 1  # Siegenthaler


def test_parity_is_maximally_immune_but_linear():
    n = 6
    f = np.array([bin(x).count("1") & 1 for x in range(1 << n)], dtype=np.uint8)
    assert resiliency(f) == n - 1
    assert nonlinearity(f) == 0 and algebraic_degree(f) == 1


def test_algebraic_immunity_and_annihilator():
    n = 4
    f = np.array([(x & 1) & (x >> 1 & 1) for x in range(16)], dtype=np.uint8)  # x0 x1
    assert algebraic_immunity(f) == 1
    g = find_annihilator(f, 1)
    assert g is not None and g.any() and not np.any(g & f)
    # an affine function has AI 1 (itself or its complement annihilates)
    assert algebraic_immunity(np.array([x & 1 for x in range(16)], dtype=np.uint8)) == 1
    assert algebraic_immunity(np.ones(16, dtype=np.uint8)) == 0


def test_inverse_sbox_n4_properties():
    s = inverse_sbox(4)
    assert is_permutation(s)
    assert sbox_nonlinearity(s) == 4
    assert differential_uniformity(s) == 4


def test_odd_inverse_and_gold_are_apn():
    assert is_apn(inverse_sbox(5))
    assert is_apn(gold_sbox(5, 1))
    assert is_apn(gold_sbox(4, 1))       # gcd(1, 4) = 1
    assert not is_apn(gold_sbox(4, 2))   # gcd(2, 4) = 2: DU 4


def test_aes_sbox_known_values():
    s = aes_sbox()
    assert s[0] == 0x63 and s[1] == 0x7C and s[0x53] == 0xED and s[255] == 0x16
    assert is_permutation(s)
    assert sbox_nonlinearity(s) == 112
    assert differential_uniformity(s) == 4
    assert sbox_degree(s) == 7


def test_lat_ddt_row_sums():
    s = inverse_sbox(4)
    d, l = ddt(s), lat(s)
    assert np.all(d.sum(axis=1) == 16)
    assert np.all(d[0, 1:] == 0) and d[0, 0] == 16
    assert l[0, 0] == 16 and np.all(l[0, 1:] == 0)  # balanced components of a permutation
    assert np.all((l * l).sum(axis=0) == 16 * 16)  # Parseval per component


def test_hill_climb_reaches_good_nonlinearity_and_balance():
    f = hill_climb_balanced(6, iterations=300, seed=7, restarts=2)
    assert is_balanced(f)
    assert nonlinearity(f) >= 22  # random balanced 6-var functions typically give ~18-20
    # deterministic
    g = hill_climb_balanced(6, iterations=300, seed=7, restarts=2)
    assert np.array_equal(f, g)


def test_field_arithmetic():
    f = GF2n(8)
    assert f.mul(0x57, 0x83) == 0xC1  # FIPS-197 example
    assert all(f.mul(x, f.inv(x)) == 1 for x in range(1, 256))
