"""Tour of the BFV and CKKS schemes with timings and error measurements."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from leveled_he import (BFV, CKKS, FloodedDecryptor, encrypted_matvec,
                        encrypted_polyval, encrypted_slot_sum, matvec_steps,
                        power_of_two_steps, recover_secret_from_decryption)


def timed(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, 1000 * (time.perf_counter() - start)


def bfv_demo() -> None:
    bfv, setup = timed(lambda: BFV(seed=7))
    bfv.make_galois_keys(power_of_two_steps(1024), swap=True)
    print(f"BFV  N={bfv.n}  t={bfv.t}  log2(Q)={bfv.Q.bit_length()}  "
          f"setup {setup:.0f} ms")
    salaries = np.random.default_rng(0).integers(10, 50, 1024)
    ct, t_enc = timed(bfv.encrypt, salaries)
    _, t_dec = timed(bfv.decrypt, ct)
    _, t_add = timed(bfv.add, ct, ct)
    print(f"  encrypt {t_enc:.1f} ms | decrypt {t_dec:.1f} ms | add {t_add:.2f} ms")
    total, t_sum = timed(encrypted_slot_sum, bfv, ct, 1024)
    print(f"  private sum of 1024 values: {bfv.decrypt(total)[0]} "
          f"(true {salaries.sum()}) in {t_sum:.0f} ms")
    power, expected = ct, salaries.copy()
    print(f"  depth 0: noise budget {bfv.noise_budget(power):3d} bits")
    for depth in range(1, 5):
        power, ms = timed(bfv.multiply, power, power)
        expected = expected * expected % bfv.t
        ok = np.array_equal(bfv.decrypt(power)[:1024] % bfv.t, expected)
        print(f"  depth {depth}: noise budget {bfv.noise_budget(power):3d} bits, "
              f"correct={ok}, multiply {ms:.0f} ms")


def ckks_demo() -> None:
    ckks = CKKS(seed=11)
    ckks.make_galois_keys(matvec_steps(16))
    print(f"\nCKKS N={ckks.n}  slots={ckks.slots}  levels={ckks.top}  "
          f"Delta=2^{int(np.log2(ckks.scale))}")
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, ckks.slots)
    ct = ckks.encrypt(x)
    print(f"  fresh error            {np.abs(ckks.decrypt(ct) - x).max():.2e}")
    power, expected = ct, x.copy()
    for depth in range(1, 5):
        power, ms = timed(ckks.multiply, power, power)
        expected = expected**2
        err = np.abs(ckks.decrypt(power) - expected).max()
        print(f"  x^{2**depth:<2d} error             {err:.2e}  ({ms:.0f} ms)")

    weights = rng.uniform(-1, 1, (16, 16))
    features = rng.uniform(-0.5, 0.5, 16)
    enc = ckks.encrypt(np.tile(features, ckks.slots // 16))
    start = time.perf_counter()
    logits = encrypted_matvec(ckks, weights, enc)
    sigmoid = [0.5, 0.197, 0.0, -0.004]
    scores = encrypted_polyval(ckks, sigmoid, logits)
    elapsed = time.perf_counter() - start
    plain = np.polyval(sigmoid[::-1], weights @ features)
    err = np.abs(ckks.decrypt(scores)[:16] - plain).max()
    print(f"  encrypted 16x16 linear layer + cubic sigmoid: max error "
          f"{err:.2e} in {elapsed:.2f} s")

    print("\nKey recovery from a shared decryption")
    ct = ckks.encrypt(x)
    for label, sigma in (("exact release", 0.0), ("flooded 2^4", 2.0**4),
                         ("flooded 2^10", 2.0**10), ("flooded 2^16", 2.0**16)):
        released = FloodedDecryptor(ckks, sigma, seed=3).decrypt(ct)
        secret = recover_secret_from_decryption(ckks, ct, released)
        broken = secret is not None and np.array_equal(secret, ckks.sk.coeffs)
        print(f"  {label:<14s} key recovered={broken!s:<5s} "
              f"precision {np.abs(released - x).max():.2e}")


if __name__ == "__main__":
    start = time.perf_counter()
    bfv_demo()
    ckks_demo()
    print(f"\ntotal {time.perf_counter() - start:.1f} s")
