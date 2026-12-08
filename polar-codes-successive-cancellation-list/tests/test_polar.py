import itertools

import numpy as np
import pytest

from polar_codes import (CRC, PolarCode, bec_erasure_probabilities, bsc_channel,
                         design_awgn_bhattacharyya, design_awgn_ga, design_bec,
                         ebn0_to_sigma, gaussian_approximation, generator_matrix,
                         polar_transform, sc_decode, scl_decode, simulate_awgn,
                         simulate_bec, awgn_channel, bec_channel)
from polar_codes.transform import bit_reversal_permutation, encode_frozen


def test_transform_matches_generator_matrix():
    rng = np.random.default_rng(1)
    for n in (2, 8, 32):
        u = rng.integers(0, 2, n, dtype=np.uint8)
        assert np.array_equal(polar_transform(u), (u @ generator_matrix(n)) % 2)


def test_transform_is_involution_and_batched():
    rng = np.random.default_rng(2)
    u = rng.integers(0, 2, (5, 16), dtype=np.uint8)
    assert np.array_equal(polar_transform(polar_transform(u)), u)
    assert np.array_equal(polar_transform(u)[3], polar_transform(u[3]))


def test_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        polar_transform(np.zeros(6, dtype=np.uint8))


def test_bit_reversal_is_permutation_involution():
    p = bit_reversal_permutation(16)
    assert sorted(p) == list(range(16))
    assert np.array_equal(p[p], np.arange(16))


def test_bec_capacity_conserved_and_polarised():
    z = bec_erasure_probabilities(256, 0.4)
    assert np.isclose((1 - z).sum(), 256 * 0.6)
    assert (z < 0.01).sum() > 50 and (z > 0.99).sum() > 50
    assert np.allclose(bec_erasure_probabilities(2, 0.5), [0.75, 0.25])


def test_bec_design_matches_known_n8():
    # Classic N=8, eps=0.5 example: worst channel is u_0, best is u_7.
    z = bec_erasure_probabilities(8, 0.5)
    assert np.argmax(z) == 0 and np.argmin(z) == 7
    mask = design_bec(8, 4, 0.5)
    assert mask.sum() == 4 and mask[7] and not mask[0]


def test_gaussian_approximation_monotone_and_consistent():
    sigma = ebn0_to_sigma(2.0, 0.5)
    m = gaussian_approximation(64, sigma)
    assert m[-1] > m[0] and m[-1] == pytest.approx(64 * 2 / sigma ** 2)
    assert np.all(np.isfinite(m))
    a, b = design_awgn_ga(64, 32, 2.0), design_awgn_bhattacharyya(64, 32, 2.0)
    assert (a & b).sum() >= 26  # estimators largely agree


def test_crc_detects_errors():
    crc = CRC("crc8")
    rng = np.random.default_rng(3)
    msg = rng.integers(0, 2, 40, dtype=np.uint8)
    word = crc.append(msg)
    assert crc.check(word)
    for i in range(len(word)):
        bad = word.copy()
        bad[i] ^= 1
        assert not crc.check(bad)


def test_sc_noiseless_roundtrip_all_rates():
    rng = np.random.default_rng(4)
    for k in (1, 8, 16, 31):
        code = PolarCode(32, k)
        msg = rng.integers(0, 2, k, dtype=np.uint8)
        llr = 10.0 * (1 - 2.0 * code.encode(msg))
        assert np.array_equal(code.decode(llr), msg)
        assert np.array_equal(code.decode(llr, exact=True), msg)


def test_scl_list_one_equals_sc():
    rng = np.random.default_rng(5)
    code = PolarCode(64, 32)
    for _ in range(10):
        msg = rng.integers(0, 2, 32, dtype=np.uint8)
        llr = awgn_channel(code.encode(msg), 0.8, rng)
        u_sc = sc_decode(llr, code.frozen)
        res = scl_decode(llr, code.frozen, list_size=1)
        assert np.array_equal(res.u[0], u_sc)


def test_full_list_is_maximum_likelihood():
    n, k = 16, 6
    code = PolarCode(n, k)
    book = np.array([code.encode(np.array(m, dtype=np.uint8))
                     for m in itertools.product([0, 1], repeat=k)])
    rng = np.random.default_rng(6)
    for _ in range(8):
        msg = rng.integers(0, 2, k, dtype=np.uint8)
        llr = awgn_channel(code.encode(msg), 1.0, rng)
        corr = (book.astype(float) * -2 + 1) @ llr
        best = book[np.argmax(corr)]
        res = scl_decode(llr, code.frozen, list_size=2 ** k, exact=True)
        assert np.array_equal(polar_transform(res.u[0]), best)
        assert np.all(np.diff(res.metric) >= 0)


def test_larger_list_never_worse_in_path_metric():
    rng = np.random.default_rng(7)
    code = PolarCode(64, 32)
    llr = awgn_channel(code.encode(rng.integers(0, 2, 32, dtype=np.uint8)), 0.9, rng)
    m = [scl_decode(llr, code.frozen, list_size=l).metric[0] for l in (1, 2, 4, 16)]
    assert all(a >= b - 1e-9 for a, b in zip(m, m[1:]))


def test_bec_decoding_recovers_when_few_erasures():
    rng = np.random.default_rng(8)
    code = PolarCode(128, 32, info_mask=design_bec(128, 32, 0.3))
    stats = simulate_bec(code, 0.15, 40, seed=9)
    assert stats.fer <= 0.05


def test_crc_aided_list_beats_sc_on_awgn():
    sc = PolarCode(64, 32 - 8 + 0, design_ebn0_db=2.5)
    crc = PolarCode(64, 24, design_ebn0_db=2.5, crc="crc8")
    a = simulate_awgn(sc, 2.0, 150, list_size=1, seed=10)
    b = simulate_awgn(crc, 2.0, 150, list_size=8, seed=10)
    assert b.fer <= a.fer + 0.02


def test_bsc_llr_signs_and_encode_frozen():
    rng = np.random.default_rng(11)
    bits = rng.integers(0, 2, 64, dtype=np.uint8)
    llr = bsc_channel(bits, 0.0001, rng)
    assert np.array_equal((llr < 0).astype(np.uint8), bits)
    mask = design_bec(16, 8, 0.5)
    msg = rng.integers(0, 2, 8, dtype=np.uint8)
    x = encode_frozen(msg, mask)
    assert np.array_equal(sc_decode(10 * (1 - 2.0 * x), ~mask)[mask], msg)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        PolarCode(16, 4, info_mask=np.ones(16, dtype=bool))
    with pytest.raises(ValueError):
        PolarCode(16, 4).encode(np.zeros(3, dtype=np.uint8))
    with pytest.raises(ValueError):
        ebn0_to_sigma(1.0, 0.0)
