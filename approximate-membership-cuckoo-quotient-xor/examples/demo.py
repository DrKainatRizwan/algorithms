"""Compare Bloom, cuckoo, quotient and xor filters on space, speed and accuracy."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from membership_filters import (BloomFilter, CuckooFilter, QuotientFilter, XorFilter,
                                bits_per_key, false_negatives, information_lower_bound,
                                measure_fpr)

N = 30_000
POS = list(range(N))
NEG = list(range(10**9, 10**9 + 100_000))


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def build_bloom(fp):
    f = BloomFilter.from_capacity(N, 2.0 ** -fp, seed=1)
    for k in POS:
        f.add(k)
    return f


def build_cuckoo(fp):
    f = CuckooFilter(N, fp_bits=fp + 3, seed=1)  # b=4 buckets need ~3 extra bits
    assert all(f.insert(k) for k in POS)
    return f


def build_quotient(fp):
    f = QuotientFilter(15, fp, seed=1)  # 32k slots, ~92% load
    assert all(f.insert(k) for k in POS)
    return f


def main():
    fp = 8
    print(f"n = {N} keys, {len(NEG)} negative queries, lower bound "
          f"{information_lower_bound(2.0 ** -fp):.2f} bits/key at eps=2^-{fp}\n")
    print(f"{'filter':<10}{'build s':>9}{'bits/key':>10}{'FPR':>10}{'FN':>5}{'query us':>10}")
    builders = [("bloom", build_bloom), ("cuckoo", build_cuckoo),
                ("quotient", build_quotient),
                ("xor", lambda fp: XorFilter(POS, fp_bits=fp, seed=1))]
    for name, build in builders:
        f, tb = timed(lambda: build(fp))
        fpr, tq = timed(lambda: measure_fpr(f, NEG))
        print(f"{name:<10}{tb:>9.2f}{bits_per_key(f):>10.2f}{fpr:>10.4f}"
              f"{false_negatives(f, POS):>5}{tq / len(NEG) * 1e6:>10.2f}")

    print("\nCuckoo filter maximum load (fp=12, b=4):")
    c = CuckooFilter(8000, fp_bits=12, seed=3)
    k = 0
    while c.insert(k):
        k += 1
    print(f"  first failure after {k} inserts, load factor {c.load_factor():.3f}")

    print("\nDeletion churn on quotient filter (q=12, r=12):")
    q = QuotientFilter(12, 12, seed=2)
    live = list(range(3000))
    for key in live:
        q.insert(key)
    for key in live[:1500]:
        q.delete(key)
    gone = sum(1 for key in live[:1500] if key in q)
    print(f"  kept keys found: {sum(1 for key in live[1500:] if key in q)}/1500, "
          f"deleted keys still reported: {gone}/1500")

    x = XorFilter(POS, fp_bits=8, seed=1)
    print(f"\nXor filter: {x.attempts} construction attempt(s), table {x.size} slots "
          f"({x.size / N:.3f} per key)")


if __name__ == "__main__":
    main()
