# Approximate Membership Filters: Cuckoo, Quotient and Xor Filters versus Bloom

## Overview

From-scratch implementations of four approximate-membership data structures in pure Python
(standard library + NumPy): a classic **Bloom filter** baseline, a **cuckoo filter** (partial-key
cuckoo hashing, deletions), a **quotient filter** (sorted runs with three metadata bits, deletions,
enumeration and merging) and a static **xor filter** built by 3-hypergraph peeling. A shared 64-bit
seeded hash layer and an analysis module (empirical FPR, bits per key, Wilson intervals,
information-theoretic bounds) make the structures directly comparable.

## How it works

* **Bloom** – `k` probes into an `m`-bit array (Kirsch–Mitzenmacher double hashing). Optimal sizing
  gives `1.44 log2(1/eps)` bits per key. No deletions.
* **Cuckoo** – a key becomes an `f`-bit fingerprint stored in bucket `i1` or `i2 = i1 xor H(fp)`.
  Full buckets evict a random resident to its alternate bucket; failed chains are rolled back so the
  filter stays consistent. FPR is about `2b / 2^f`; loads of ~95% are reachable for `b = 4`.
* **Quotient** – the hash is split into quotient (canonical slot) and remainder. Remainders with the
  same quotient form a sorted run; runs are packed contiguously and shifted right on collision.
  Occupied / continuation / shifted bits let the run start be found by walking the cluster. Deletion
  re-encodes the affected cluster; two filters with equal parameters merge without the original keys.
* **Xor** – each key hashes to one slot in each third of a table of `1.23 n + 32` fingerprints.
  Peeling the hypergraph (repeatedly removing slots of degree one) yields an order in which
  fingerprints are assigned so that `B[h0] ^ B[h1] ^ B[h2] = fp(key)`. Failed peels retry with a new seed.

## Complexity

| Structure | Insert | Lookup | Delete | Space (bits/key) |
|-----------|--------|--------|--------|------------------|
| Bloom | O(k) | O(k) | – | 1.44 log2(1/eps) |
| Cuckoo | O(1) expected | O(1) (2 buckets) | O(1) | (log2(1/eps) + log2(2b)) / load |
| Quotient | O(cluster) expected O(1) | O(cluster) | O(cluster) | (r + 3) / load |
| Xor | O(n) build | O(1), 3 reads | – | 1.23 log2(1/eps) |

All structures use O(n) space; the information lower bound is `log2(1/eps)` bits per key.

## Usage

```python
from membership_filters import CuckooFilter, QuotientFilter, XorFilter

cf = CuckooFilter(10_000, fp_bits=12, seed=1)
cf.insert("alice"); assert "alice" in cf; cf.delete("alice")

qf = QuotientFilter(q_bits=14, r_bits=10)
qf.insert(42); merged = qf.merge(QuotientFilter(14, 10))

xf = XorFilter(range(100_000), fp_bits=8)
assert 12345 in xf
```

Run `python examples/demo.py` for the benchmark and `python -m pytest -q` for the 16 tests.

## Results

`n = 30,000` integer keys, 100,000 absent queries, 8-bit target (lower bound 8.00 bits/key):

| Filter | Bits/key | Measured FPR | False negatives | Query (µs) |
|--------|---------:|-------------:|----------------:|-----------:|
| Bloom | 11.54 | 0.0037 | 0 | 2.17 |
| Cuckoo (11-bit fp) | 12.01 | 0.0037 | 0 | 1.89 |
| Quotient (r=8, 92% load) | 12.03 | 0.0040 | 0 | 5.68 |
| Xor (8-bit fp) | 9.85 | 0.0041 | 0 | 2.03 |

The cuckoo filter (`b = 4`, 12-bit fingerprints) first failed to insert after 15,865 keys at a load
factor of 0.968. The xor filter needed 2 construction attempts and used 1.231 slots per key.
Deleting half of 3,000 keys from a quotient filter left all 1,500 survivors intact and none of the
deleted keys reported.

## References

* B. H. Bloom, "Space/time trade-offs in hash coding with allowable errors", CACM 1970.
* B. Fan, D. Andersen, M. Kaminsky, M. Mitzenmacher, "Cuckoo Filter: Practically Better Than Bloom", CoNEXT 2014.
* M. A. Bender et al., "Don't Thrash: How to Cache Your Hash on Flash", PVLDB 2012.
* T. M. Graf, D. Lemire, "Xor Filters: Faster and Smaller Than Bloom and Cuckoo Filters", JEA 2020.
* A. Kirsch, M. Mitzenmacher, "Less Hashing, Same Performance: Building a Better Bloom Filter", 2006.

---

**Author:** Dr. Kainat Rizwan
