"""Key generation, decoding, decoding attacks and CCA pitfalls."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goppa_mceliece import McEliece, NiederreiterKEM, lee_brickell, prange, stern, work_factor
from goppa_mceliece.attacks import decryption_oracle, message_resend_attack, reaction_attack
from goppa_mceliece.isd import success_probability
from goppa_mceliece.linalg import matmul, random_error


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def main() -> None:
    rng = np.random.default_rng(2027)

    print("== Niederreiter KEM ==")
    for m, t in [(8, 10), (9, 20), (10, 40)]:
        kem, keygen = timed(lambda: NiederreiterKEM(m, t, rng))
        (ct, key), enc = timed(lambda: kem.encapsulate(rng))
        out, dec = timed(lambda: kem.decapsulate(ct))
        print(f"n={kem.pke.n:5d} k={kem.pke.n - kem.pke.r:4d} t={t:2d} "
              f"pk={kem.pke.public_key_bits / 8192:5.1f} KiB  keygen {keygen:5.2f}s  "
              f"encap {enc * 1e3:4.1f}ms  decap {dec * 1e3:5.1f}ms  ok={out == key}")

    print("\n== Information-set decoding, random [120,60] code, weight 7 ==")
    trials = 10
    instances = []
    for _ in range(trials):
        h = rng.integers(0, 2, size=(60, 120), dtype=np.uint8)
        instances.append((h, matmul(h, random_error(120, 7, rng))))
    for name, solver, key in [("prange", prange, "prange"),
                              ("lee-brickell", lee_brickell, "lee-brickell"),
                              ("stern", stern, "stern")]:
        results, elapsed = timed(lambda: [solver(h, s, 7, rng) for h, s in instances])
        mean = np.mean([r.iterations for r in results])
        expected = 2 ** -success_probability(120, 60, 7, key)
        print(f"{name:13s} mean iterations {mean:7.1f} (theory {expected:6.1f})  "
              f"mean time {elapsed / trials * 1e3:6.1f}ms")

    print("\n== Estimated attack cost (log2 bit operations) ==")
    for n, k, t in [(1024, 524, 50), (3488, 2720, 64), (6960, 5413, 119)]:
        print(f"[{n},{k},{t}]  prange {work_factor(n, k, t, 'prange'):6.1f}  "
              f"lee-brickell {work_factor(n, k, t, 'lee-brickell'):6.1f}  "
              f"stern {work_factor(n, k, t, 'stern'):6.1f}")

    print("\n== Attacks on textbook McEliece ==")
    scheme = McEliece(9, 18, rng)
    msg = rng.integers(0, 2, size=scheme.k, dtype=np.uint8)
    c1, c2 = scheme.encrypt(msg, rng), scheme.encrypt(msg, rng)
    error, elapsed = timed(lambda: reaction_attack(c1, decryption_oracle(scheme)))
    exact = np.array_equal(error, c1 ^ matmul(msg, scheme.public_key))
    print(f"reaction attack: {scheme.n} queries, error recovered={exact} ({elapsed:.2f}s)")
    found, elapsed = timed(
        lambda: message_resend_attack(scheme.public_key, c1, c2, scheme.t, rng))
    ok = found is not None and np.array_equal(found[0], msg)
    print(f"message-resend attack: recovered={ok} after "
          f"{found[1] if found else '-'} information sets ({elapsed:.2f}s)")


if __name__ == "__main__":
    main()
