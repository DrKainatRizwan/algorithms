"""Tour of the library: key generation, signing, robustness and attacks."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from threshold_sig import attacks, curve, frost, musig2, roast, sharing  # noqa: E402
from threshold_sig.curve import N  # noqa: E402


def timed(function: Callable[[], object], repeats: int = 1) -> tuple[object, float]:
    """Return the last result and the mean wall time in milliseconds."""
    start = time.perf_counter()
    for _ in range(repeats):
        result = function()
    return result, 1000 * (time.perf_counter() - start) / repeats


def main() -> None:
    rng = random.Random(7)
    curve.sign(1, b"warm-up")  # builds the fixed-base table

    print("== FROST after a distributed key generation ==")
    print(f"{'t-of-n':>8} {'DKG ms':>9} {'sign ms':>9} {'valid':>6}")
    for t, n in [(2, 3), (3, 5), (7, 10), (11, 15)]:
        (packages, _), dkg_ms = timed(lambda: sharing.run_dkg(t, n, rng))
        quorum = list(range(1, t + 1))
        signature, sign_ms = timed(
            lambda: frost.sign_with_quorum(packages, quorum, b"demo", rng), 3
        )
        ok = curve.verify(packages[1].group_key.xonly(), b"demo", signature)
        print(f"{f'{t}-{n}':>8} {dkg_ms:9.1f} {sign_ms:9.1f} {str(ok):>6}")

    print("\n== MuSig2 (n-of-n) ==")
    for size in (2, 8, 32):
        signers = [musig2.MuSigSigner(rng.randrange(1, N), rng) for _ in range(size)]
        (public, signature), ms = timed(lambda: musig2.sign_all(signers, b"demo"))
        print(f"n={size:<3} {ms:7.1f} ms  signature {len(signature)} bytes  "
              f"valid={curve.verify(public, b'demo', signature)}")

    print("\n== ROAST with n - t faulty signers (5-of-12, 20 runs) ==")
    packages = sharing.trusted_dealer(5, 12, rng)
    for behaviour in (roast.Behaviour.SILENT, roast.Behaviour.INVALID):
        counts = []
        for trial in range(20):
            faulty = rng.sample(range(1, 13), 7)
            result = roast.run_roast(
                packages, f"{trial}".encode(), {i: behaviour for i in faulty}, rng
            )
            counts.append(result.sessions)
        print(f"{behaviour.value:>8}: mean sessions {sum(counts) / len(counts):.2f}, "
              f"worst {max(counts)} (bound 8)")

    print("\n== Batch verification ==")
    for size in (16, 128):
        items = []
        for i in range(size):
            secret, message = rng.randrange(1, N), f"msg {i}".encode()
            items.append((curve.public_key(secret), message, curve.sign(secret, message)))
        one, single_ms = timed(lambda: all(curve.verify(*item) for item in items))
        many, batch_ms = timed(lambda: curve.batch_verify(items, rng))
        print(f"{size:4d} signatures: one-by-one {single_ms:7.1f} ms, batch {batch_ms:6.1f} ms "
              f"({single_ms / batch_ms:.1f}x), both valid={bool(one and many)}")

    print("\n== Attacks on naive multi-signing ==")
    x, peer = rng.randrange(1, N), rng.randrange(1, N)
    victim = attacks.NaiveSigner(x, rng, deterministic=True)
    joint = attacks.joint_key(victim.public, peer)
    leaked = attacks.deterministic_nonce_attack(victim, joint, rng)
    print(f"deterministic nonce: key recovered from 2 sessions = {leaked == x}")
    for sessions in (128, 256):
        victim = attacks.NaiveSigner(x, rng)
        forged, ms = timed(
            lambda: attacks.ros_forgery(victim, peer, b"drain wallet", rng, sessions)
        )
        print(f"ROS with {sessions} concurrent sessions: forgery accepted="
              f"{curve.verify(joint.xonly(), b'drain wallet', forged)} ({ms:.0f} ms)")


if __name__ == "__main__":
    main()
