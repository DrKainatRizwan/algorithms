import numpy as np
import pytest

from leveled_he import (FloodedDecryptor, encrypted_matvec, encrypted_polyval,
                        encrypted_slot_sum, recover_secret_from_decryption)


def vec(ckks, seed, bound=1.0):
    return np.random.default_rng(seed).uniform(-bound, bound, ckks.slots)


def test_encoding_precision(ckks):
    z = vec(ckks, 0) + 1j * vec(ckks, 1)
    decoded = ckks.decode(ckks.encode(z), ckks.scale)
    assert np.abs(decoded - z).max() < 1e-5


def test_add_and_multiply(ckks):
    x, y = vec(ckks, 2), vec(ckks, 3)
    cx, cy = ckks.encrypt(x), ckks.encrypt(y)
    assert np.abs(ckks.decrypt(ckks.add(cx, cy)) - (x + y)).max() < 1e-3
    product = ckks.multiply(cx, cy)
    assert product.level == cx.level - 1
    assert np.abs(ckks.decrypt(product) - x * y).max() < 1e-3


def test_repeated_squaring_uses_the_whole_chain(ckks):
    x = vec(ckks, 4)
    ct, expected = ckks.encrypt(x), x.copy()
    for _ in range(4):
        ct, expected = ckks.multiply(ct, ct), expected**2
    assert ct.level == 1
    assert np.abs(ckks.decrypt(ct) - expected).max() < 1e-2
    with pytest.raises(ValueError):
        ckks.rescale(ct)


def test_scale_mismatch_is_detected_and_repaired(ckks):
    x = vec(ckks, 5)
    fresh = ckks.encrypt(x)
    squared = ckks.multiply(fresh, fresh)
    with pytest.raises(ValueError):
        ckks.add(squared, fresh)
    matched = ckks.match_scale(fresh, squared.level, squared.scale)
    total = ckks.decrypt(ckks.add(squared, matched))
    assert np.abs(total - (x**2 + x)).max() < 1e-3


def test_rotation_conjugation_and_sum(ckks):
    z = vec(ckks, 6) + 1j * vec(ckks, 7)
    ct = ckks.encrypt(z)
    assert np.abs(ckks.decrypt(ckks.rotate(ct, 5)) - np.roll(z, -5)).max() < 1e-3
    assert np.abs(ckks.decrypt(ckks.conjugate(ct)) - z.conj()).max() < 1e-3
    total = ckks.decrypt(encrypted_slot_sum(ckks, ct, 8))
    expected = sum(np.roll(z, -k) for k in range(8))
    assert np.abs(total - expected).max() < 1e-2


def test_polynomial_evaluation(ckks):
    x = vec(ckks, 8, 3.0)
    coeffs = [0.5, 0.197, 0.0, -0.004]
    out = ckks.decrypt(encrypted_polyval(ckks, coeffs, ckks.encrypt(x)))
    assert np.abs(out - np.polyval(coeffs[::-1], x)).max() < 1e-3


def test_matrix_vector_product(ckks):
    rng = np.random.default_rng(9)
    matrix, v = rng.uniform(-1, 1, (8, 8)), rng.uniform(-1, 1, 8)
    ct = ckks.encrypt(np.tile(v, ckks.slots // 8))
    out = ckks.decrypt(encrypted_matvec(ckks, matrix, ct))[:8]
    assert np.abs(out - matrix @ v).max() < 1e-2


def test_shared_decryption_leaks_the_secret_key(ckks):
    ct = ckks.encrypt(vec(ckks, 10))
    recovered = recover_secret_from_decryption(ckks, ct, ckks.decrypt(ct))
    assert recovered is not None
    assert np.array_equal(recovered, ckks.sk.coeffs)


def test_noise_flooding_blocks_recovery(ckks):
    x = vec(ckks, 11)
    ct = ckks.encrypt(x)
    released = FloodedDecryptor(ckks, sigma=2**10, seed=0).decrypt(ct)
    assert recover_secret_from_decryption(ckks, ct, released) is None
    assert np.abs(released - x).max() < 1e-2
