"""Demo: hash-based signatures from one-time to hypertree schemes."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hash_signatures import (HyperTreeSigner, LamportKeyPair, MerkleSigner, Wots, WotsParams,
                             attacks, hypertree, lamport, mss, wots)

SEED = b"demo-seed-0123456789abcdef-demo!"[:32]
PUB = b"P" * 32


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, (time.perf_counter() - t) * 1000


def main() -> None:
    print("== Lamport one-time signature ==")
    kp = LamportKeyPair.generate(SEED)
    sig = kp.sign(b"transfer 5")
    print("valid:", lamport.verify(kp.pk, b"transfer 5", sig),
          "| forged msg valid:", lamport.verify(kp.pk, b"transfer 500", sig))
    print(f"sizes: signature {lamport.signature_size()} B, public key {lamport.public_key_size()} B")
    for k in (1, 4, 8, 12):
        print(f"  after {k:2d} reused sigs, P(random msg forgeable) = "
              f"{attacks.lamport_forgery_probability(k):.3e}")
    kp2 = LamportKeyPair.generate(b"k" * 32)
    found = attacks.lamport_reuse_search(kp2, [f"m{i}".encode() for i in range(14)], 100000)
    print("key-reuse forgery found:", found[0] if found else None)

    print("\n== Winternitz parameter trade-off ==")
    print(f"{'w':>4} {'chains':>7} {'sig bytes':>10} {'keygen ms':>10} {'sign ms':>8} {'verify ms':>10}")
    for w in (4, 16, 256):
        p = WotsParams(w)
        k = Wots(SEED, PUB, (0,), p)
        pk, tk = timed(k.public_key)
        s, ts = timed(lambda: k.sign(b"msg"))
        ok, tv = timed(lambda: wots.verify(pk, s, b"msg", PUB, (0,), p))
        assert ok
        print(f"{w:>4} {p.length:>7} {p.signature_size():>10} {tk:>10.1f} {ts:>8.1f} {tv:>10.1f}")

    print("\n== Merkle signature scheme (height 4, w=16) ==")
    signer, tk = timed(lambda: MerkleSigner(SEED, height=4, w=16))
    pk = signer.public_key
    print(f"keygen {tk:.0f} ms, capacity {1 << pk.height}, root {mss.fingerprint(pk)}")
    s, ts = timed(lambda: signer.sign(b"block 1"))
    ok, tv = timed(lambda: mss.verify(pk, b"block 1", s))
    print(f"sign {ts:.2f} ms, verify {tv:.1f} ms, valid={ok}, signature {s.size()} B")

    print("\n== Hypertree (2 layers x height 3, capacity 64) ==")
    ht, tk = timed(lambda: HyperTreeSigner(SEED, layers=2, height=3))
    print(f"keygen {tk:.0f} ms, trees built {ht.trees_built}")
    for i in range(12):
        m = f"tx{i}".encode()
        hs = ht.sign(m)
        assert hypertree.verify(ht.public_key, m, hs, 2, 3)
    print(f"12 signatures verified, trees built {ht.trees_built}, signature {hs.size()} B")


if __name__ == "__main__":
    main()
