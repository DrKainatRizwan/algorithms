"""Walk through evaluation, proofs, applications and forgeries."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from delay_proofs import (  # noqa: E402
    ClassGroup, RSAGroup, create_puzzle, evaluate, pietrzak_prove, pietrzak_verify,
    solve_puzzle, wesolowski_prove, wesolowski_verify,
)
from delay_proofs.attacks import (  # noqa: E402
    forge_low_order, forge_weak_fiat_shamir, forge_with_order, weak_rsa_instance, weak_verify,
)
from delay_proofs.beacon import last_revealer_bias  # noqa: E402
from delay_proofs.proofs import (  # noqa: E402
    quotient_power, quotient_power_windowed, wesolowski_challenge,
)


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def benchmark(name, group, delay):
    x = group.hash_to_element(b"input")
    (y, _), t_eval = timed(lambda: evaluate(group, x, delay))
    (_, wes), t_wp = timed(lambda: wesolowski_prove(group, x, delay, kappa=6, gamma=2))
    (_, pie), t_pp = timed(lambda: pietrzak_prove(group, x, delay, cached_rounds=3))
    ok_w, t_wv = timed(lambda: wesolowski_verify(group, x, y, delay, wes))
    ok_p, t_pv = timed(lambda: pietrzak_verify(group, x, y, delay, pie))
    assert ok_w and ok_p
    size = len(group.encode(x))
    print(f"\n{name}, T = {delay}; evaluation {t_eval * 1000:.0f} ms")
    print(f"  {'scheme':<11}{'eval+prove ms':>14}{'verify ms':>11}{'proof bytes':>13}")
    print(f"  {'Wesolowski':<11}{t_wp * 1000:>14.0f}{t_wv * 1000:>11.2f}{size:>13}")
    print(f"  {'Pietrzak':<11}{t_pp * 1000:>14.0f}{t_pv * 1000:>11.2f}"
          f"{size * len(pie.midpoints):>13}")


def prover_comparison(group, delay):
    x = group.hash_to_element(b"input")
    y, checkpoints = evaluate(group, x, delay, 12)
    prime = wesolowski_challenge(group, x, y, delay)
    slow, t_slow = timed(lambda: quotient_power(group, x, delay, prime))
    fast, t_fast = timed(lambda: quotient_power_windowed(group, checkpoints, delay, prime, 6, 2))
    assert slow == fast
    print(f"\nWesolowski proof step alone: long division {t_slow * 1000:.0f} ms, "
          f"bucketed {t_fast * 1000:.0f} ms ({t_slow / t_fast:.1f}x faster)")


def main() -> None:
    rsa, phi = RSAGroup.generate(1024, random.Random(7))
    classgroup = ClassGroup.from_seed(b"demo", bits=512)
    benchmark("RSA-1024", rsa, 1 << 14)
    benchmark("Class group, 512-bit discriminant", classgroup, 1 << 11)
    prover_comparison(classgroup, 1 << 11)

    puzzle, t_make = timed(lambda: create_puzzle(b"open me later", 100_000, 1024, random.Random(9)))
    message, t_open = timed(lambda: solve_puzzle(puzzle))
    print(f"\nTime-lock puzzle, T = 100000: sealed in {t_make:.2f} s (includes key generation), "
          f"opened in {t_open:.2f} s -> {message.decode()!r}")

    print("\nForgeries")
    x = rsa.hash_to_element(b"x")
    fake = rsa.hash_to_element(b"fake")
    proof = forge_with_order(rsa, x, fake, 10**9, phi)
    print("  known phi(N), Wesolowski:      accepted =",
          wesolowski_verify(rsa, x, fake, 10**9, proof))
    unsafe = RSAGroup(rsa.modulus, quotient=False)
    ux = unsafe.hash_to_element(b"x")
    y_bad, p_bad = forge_low_order(unsafe, ux, 1024, rsa.modulus - 1, 2, attempts=64)
    print("  element -1 without quotient:   accepted =",
          pietrzak_verify(unsafe, ux, y_bad, 1024, p_bad))
    weak, z = weak_rsa_instance(101, 512, random.Random(4))
    wx = weak.hash_to_element(b"x")
    y_bad, p_bad = forge_low_order(weak, wx, 1024, z, 101, attempts=2000)
    print("  planted element of order 101:  accepted =",
          pietrzak_verify(weak, wx, y_bad, 1024, p_bad))
    cx = classgroup.hash_to_element(b"x")
    y_bad, w_bad = forge_weak_fiat_shamir(classgroup, cx, 10**12, b"s")
    print("  output omitted from challenge: accepted =",
          weak_verify(classgroup, cx, y_bad, 10**12, w_bad))

    print("\nLast-revealer bias over 20000 rounds (target bit frequency)")
    for choices in (2, 4, 8):
        plain = last_revealer_bias(20000, choices, float("inf"), seed=1)
        delayed = last_revealer_bias(20000, choices, 0, seed=1)
        print(f"  {choices} candidate reveals: hash beacon {plain:.3f}, delay beacon {delayed:.3f}")


if __name__ == "__main__":
    main()
