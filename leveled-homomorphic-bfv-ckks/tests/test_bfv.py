import numpy as np
import pytest

from leveled_he import encrypted_matvec, encrypted_slot_sum


def centred(x, t):
    x = np.asarray(x) % t
    return np.where(x > t // 2, x - t, x)


def data(bfv, seed):
    return np.random.default_rng(seed).integers(-50, 50, bfv.n)


def test_encode_and_encrypt_roundtrip(bfv):
    x = data(bfv, 0)
    assert np.array_equal(bfv.decode(bfv.encode(x)), x)
    assert np.array_equal(bfv.decrypt(bfv.encrypt(x)), x)


def test_addition_and_plaintext_operations(bfv):
    x, y = data(bfv, 1), data(bfv, 2)
    cx, cy = bfv.encrypt(x), bfv.encrypt(y)
    assert np.array_equal(bfv.decrypt(bfv.add(cx, cy)), x + y)
    assert np.array_equal(bfv.decrypt(bfv.sub(cx, cy)), x - y)
    assert np.array_equal(bfv.decrypt(bfv.add_plain(cx, y)), x + y)
    assert np.array_equal(bfv.decrypt(bfv.mul_plain(cx, y)),
                          centred(x * y, bfv.t))


def test_multiplication_with_and_without_relinearisation(bfv):
    x, y = data(bfv, 3), data(bfv, 4)
    cx, cy = bfv.encrypt(x), bfv.encrypt(y)
    raw = bfv.multiply(cx, cy, relinearize=False)
    assert raw.degree == 2
    relin = bfv.relinearize(raw)
    assert relin.degree == 1
    expected = centred(x * y, bfv.t)
    assert np.array_equal(bfv.decrypt(raw), expected)
    assert np.array_equal(bfv.decrypt(relin), expected)
    with pytest.raises(ValueError):
        bfv.multiply(raw, cy)


def test_noise_budget_shrinks_across_depth_three(bfv):
    x = data(bfv, 5)
    ct, expected = bfv.encrypt(x), x.copy()
    budgets = [bfv.noise_budget(ct)]
    for _ in range(3):
        ct = bfv.multiply(ct, ct)
        expected = centred(expected * expected, bfv.t)
        budgets.append(bfv.noise_budget(ct))
        assert np.array_equal(bfv.decrypt(ct), expected)
    assert all(a > b for a, b in zip(budgets, budgets[1:]))
    assert budgets[-1] > 0


def test_rotation_and_row_swap(bfv):
    x = data(bfv, 6)
    rows = x.reshape(2, -1)
    ct = bfv.encrypt(x)
    assert np.array_equal(bfv.decrypt(bfv.rotate(ct, 3)),
                          np.roll(rows, -3, axis=1).ravel())
    assert np.array_equal(bfv.decrypt(bfv.swap_rows(ct)), rows[::-1].ravel())
    with pytest.raises(KeyError):
        bfv.rotate(ct, 11)


def test_slot_sum(bfv):
    x = data(bfv, 7)
    total = bfv.decrypt(encrypted_slot_sum(bfv, bfv.encrypt(x), bfv.n // 2))
    rows = x.reshape(2, -1).sum(axis=1)
    assert np.all(total[:bfv.n // 2] == rows[0])
    assert np.all(total[bfv.n // 2:] == rows[1])


def test_encrypted_matrix_vector_product(bfv):
    rng = np.random.default_rng(8)
    matrix, v = rng.integers(-9, 10, (8, 8)), rng.integers(-9, 10, 8)
    out = encrypted_matvec(bfv, matrix, bfv.encrypt(np.tile(v, bfv.n // 8)))
    assert np.array_equal(bfv.decrypt(out)[:8], matrix @ v)
