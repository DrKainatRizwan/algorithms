from threshold_sig import curve
from threshold_sig.curve import G, INFINITY, N


def test_group_laws(rng):
    a, b = rng.randrange(N), rng.randrange(N)
    A, B = a * G, b * G
    assert A + B == (a + b) * G
    assert b * A == (a * b % N) * G
    assert A - A == INFINITY
    assert A + A == A.double()
    assert N * G == INFINITY and (N - 1) * G == -G


def test_bip340_official_vector_zero():
    message = bytes(32)
    expected = bytes.fromhex(
        "E907831F80848D1069A5371B402410364BDF1C5F8307B0084C55F1CE2DCA8215"
        "25F66A4A85EA8B71E482A74F382D2CE5EBEEE8FDB2172F477DF4900D310536C0"
    )
    public = bytes.fromhex("F9308A019258C31049344F85F89D5229B531C845836F99B08601F113BCE036F9")
    assert curve.public_key(3) == public
    assert curve.sign(3, message, bytes(32)) == expected
    assert curve.verify(public, message, expected)


def test_verify_rejects_tampering_and_malformed_input():
    public = curve.public_key(12345)
    signature = curve.sign(12345, b"hello")
    assert curve.verify(public, b"hello", signature)
    assert not curve.verify(public, b"hellp", signature)
    assert not curve.verify(public, b"hello", signature[:32] + N.to_bytes(32, "big"))
    assert not curve.verify(public, b"hello", signature[:63])
    flipped = signature[:63] + bytes([signature[63] ^ 1])
    assert not curve.verify(public, b"hello", flipped)


def test_multi_scalar_mul_matches_naive_sum(rng):
    for size in (1, 7, 40):
        ks = [rng.randrange(N) for _ in range(size)]
        points = [rng.randrange(1, N) * G for _ in range(size)]
        naive = INFINITY
        for k, point in zip(ks, points):
            naive = naive + k * point
        assert curve.multi_scalar_mul(ks, points) == naive


def test_batch_verify(rng):
    items = []
    for i in range(1, 9):
        msg = f"m{i}".encode()
        items.append((curve.public_key(i * 977), msg, curve.sign(i * 977, msg)))
    assert curve.batch_verify(items, rng)
    pk, _, sig = items[3]
    items[3] = (pk, b"forged", sig)
    assert not curve.batch_verify(items, rng)
