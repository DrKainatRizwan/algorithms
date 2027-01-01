import numpy as np
import pytest

from goppa_mceliece import DecodingFailure, GoppaCode
from goppa_mceliece.linalg import matmul, random_error


@pytest.fixture(scope="module")
def code():
    return GoppaCode.random(7, 6, np.random.default_rng(3))


def random_codeword(code, rng):
    return matmul(rng.integers(0, 2, size=code.k, dtype=np.uint8), code.generator)


def test_dimensions_and_generator(code):
    assert code.n == 128
    assert code.k >= 128 - 7 * 6
    assert not matmul(code.parity_check, code.generator.T).any()


@pytest.mark.parametrize("weight", range(7))
def test_patterson_corrects_up_to_t(code, weight):
    rng = np.random.default_rng(10 + weight)
    for _ in range(15):
        c = random_codeword(code, rng)
        e = random_error(code.n, weight, rng)
        assert np.array_equal(code.decode_error(c ^ e), e)
        assert np.array_equal(code.decode(c ^ e), c)


def test_syndrome_polynomial_agrees_with_definition(code):
    word = random_error(code.n, 9, np.random.default_rng(4))
    ring = code.ring
    total = ring.poly([])
    for a in code.support[np.flatnonzero(word)]:
        total = ring.add(total, ring.inverse_mod(ring.poly([a, 1]), code.g))
    assert np.array_equal(code.syndrome_polynomial(word), total)


def test_beyond_radius_never_returns_invalid_word(code):
    rng = np.random.default_rng(5)
    failures = 0
    for _ in range(30):
        word = random_codeword(code, rng) ^ random_error(code.n, 12, rng)
        try:
            out = code.decode(word)
        except DecodingFailure:
            failures += 1
        else:
            assert code.contains(out) and (out ^ word).sum() <= code.t
    assert failures > 20


def test_minimum_distance_of_tiny_code():
    small = GoppaCode.random(5, 3, np.random.default_rng(6))
    k = small.k
    messages = (np.arange(1, 2**k)[:, None] >> np.arange(k)) & 1
    weights = matmul(messages, small.generator).sum(axis=1)
    assert weights.min() >= 2 * small.t + 1


def test_invalid_parameters_rejected(code):
    with pytest.raises(ValueError):
        GoppaCode.random(5, 7, np.random.default_rng(0))
    with pytest.raises(ValueError):
        GoppaCode(code.field, code.support, code.ring.poly([0, 0, 1]))
