from math import comb

import numpy as np
import pytest

from goppa_mceliece import (
    McEliece,
    Niederreiter,
    NiederreiterKEM,
    lee_brickell,
    prange,
    rank_error,
    stern,
    unrank_error,
    work_factor,
)
from goppa_mceliece.attacks import (
    decryption_oracle,
    maul,
    message_resend_attack,
    reaction_attack,
)
from goppa_mceliece.linalg import matmul, random_error


@pytest.fixture(scope="module")
def mceliece():
    return McEliece(7, 7, np.random.default_rng(7))


def test_mceliece_round_trip_and_malleability(mceliece):
    rng = np.random.default_rng(8)
    for _ in range(10):
        msg = rng.integers(0, 2, size=mceliece.k, dtype=np.uint8)
        delta = rng.integers(0, 2, size=mceliece.k, dtype=np.uint8)
        c = mceliece.encrypt(msg, rng)
        assert np.array_equal(mceliece.decrypt(c), msg)
        forged = maul(mceliece.public_key, c, delta)
        assert np.array_equal(mceliece.decrypt(forged), msg ^ delta)


def test_constant_weight_encoding_is_a_bijection():
    words = [unrank_error(i, 9, 3) for i in range(comb(9, 3))]
    assert len({w.tobytes() for w in words}) == comb(9, 3)
    assert all(w.sum() == 3 and rank_error(w) == i for i, w in enumerate(words))
    with pytest.raises(ValueError):
        unrank_error(comb(9, 3), 9, 3)


def test_niederreiter_round_trip():
    rng = np.random.default_rng(9)
    scheme = Niederreiter(7, 6, rng)
    assert np.array_equal(scheme.public_key[:, : scheme.r], np.eye(scheme.r))
    for _ in range(10):
        e = random_error(scheme.n, scheme.t, rng)
        assert np.array_equal(scheme.decrypt(scheme.encrypt(e)), e)
    with pytest.raises(ValueError):
        scheme.encrypt(random_error(scheme.n, 2, rng))


def test_kem_agreement_and_implicit_rejection():
    rng = np.random.default_rng(11)
    kem = NiederreiterKEM(7, 6, rng)
    (syndrome, confirm), key = kem.encapsulate(rng)
    assert kem.decapsulate((syndrome, confirm)) == key
    bad = syndrome.copy()
    bad[0] ^= 1
    for forged in [(bad, confirm), (syndrome, bytes(32))]:
        rejected = kem.decapsulate(forged)
        assert rejected != key and len(rejected) == 32
        assert kem.decapsulate(forged) == rejected


@pytest.mark.parametrize("solver", [prange, lee_brickell, stern])
def test_information_set_decoding(solver):
    rng = np.random.default_rng(12)
    h = rng.integers(0, 2, size=(30, 60), dtype=np.uint8)
    s = matmul(h, random_error(60, 5, rng))
    result = solver(h, s, 5, rng)
    assert result is not None and result.error.sum() == 5
    assert np.array_equal(matmul(h, result.error), s)


def test_stern_handles_clustered_errors():
    rng = np.random.default_rng(16)
    h = rng.integers(0, 2, size=(30, 60), dtype=np.uint8)
    error = np.zeros(60, dtype=np.uint8)
    error[:6] = 1
    result = stern(h, matmul(h, error), 6, rng, window=4, max_iterations=500)
    assert result is not None and result.error.sum() == 6
    assert np.array_equal(matmul(h, result.error), matmul(h, error))


def test_isd_gives_up_when_no_solution():
    rng = np.random.default_rng(13)
    h = np.concatenate([np.eye(10, dtype=np.uint8)] * 2, axis=1)
    assert prange(h, np.ones(10, dtype=np.uint8), 3, rng, max_iterations=20) is None


def test_work_factor_ordering_on_standard_parameters():
    args = (3488, 2720, 64)
    plain = work_factor(*args, "prange")
    better = work_factor(*args, "stern")
    assert 130 < better < plain < 180


def test_reaction_attack_recovers_error(mceliece):
    rng = np.random.default_rng(14)
    msg = rng.integers(0, 2, size=mceliece.k, dtype=np.uint8)
    c = mceliece.encrypt(msg, rng)
    error = reaction_attack(c, decryption_oracle(mceliece))
    assert np.array_equal(error, c ^ matmul(msg, mceliece.public_key))


def test_message_resend_attack(mceliece):
    rng = np.random.default_rng(15)
    msg = rng.integers(0, 2, size=mceliece.k, dtype=np.uint8)
    c1, c2 = mceliece.encrypt(msg, rng), mceliece.encrypt(msg, rng)
    found = message_resend_attack(mceliece.public_key, c1, c2, mceliece.t, rng)
    assert found is not None and np.array_equal(found[0], msg)
