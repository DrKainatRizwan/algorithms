# Streaming Quantile Sketches: Greenwald-Khanna, KLL, t-digest and Reservoir Sampling

## Overview
Computing percentiles over a stream that does not fit in memory needs a summary
that is small, mergeable and has a provable error. This project implements three
quantile sketches and three reservoir samplers from scratch (numpy only):

| Module | Contents |
|--------|----------|
| `gk.py` | Greenwald-Khanna deterministic eps-approximate summary |
| `kll.py` | KLL randomised compactor sketch with merge |
| `tdigest.py` | Merging t-digest with the k1 arcsine scale function |
| `reservoir.py` | Algorithm R, Algorithm L (skip-ahead) and weighted A-Res |
| `exact.py`, `streams.py` | Exact ground truth, stream generators, rank-error metric |

## How it works
* **GK** stores tuples `(v, g, delta)` whose prefix sums bound the rank of each
  value. A new item is inserted with `delta = floor(2 eps n) - 1`; periodic
  compression merges neighbours while `g_i + g_{i+1} + delta_{i+1} <= floor(2 eps n)`.
  Every rank answer is within `eps * n`, deterministically.
* **KLL** keeps a stack of compactors; level `h` holds items of weight `2^h` and has
  capacity `k (2/3)^(top-h)`. An over-full level is sorted and a random half
  (odd or even positions) is promoted, so ranks stay unbiased. Rank error is O(1/k).
* **t-digest** clusters points into weighted centroids, limiting each cluster so
  `k(q_right) - k(q_left) <= 1` for `k(q) = delta/(2 pi) asin(2q-1)`. Clusters are tiny
  in the tails, giving very accurate extreme quantiles; queries interpolate between centroid centres.
* **Reservoir sampling** maintains a uniform size-k sample: Algorithm R draws once per
  item, Algorithm L draws a geometric skip so only O(k log(n/k)) random numbers are
  needed, and A-Res keeps the k largest keys `u^(1/w)` for weighted sampling.

## Complexity
| Structure | Space | Update | Query |
|-----------|-------|--------|-------|
| GK | O((1/eps) log(eps n)) | O(size) insert, amortised compress | O(size) |
| KLL | O(k) | O(1) amortised | O(k log k) |
| t-digest | O(compression) | O(1) amortised, O(m log m) compress | O(m) |
| Reservoir R / L / A-Res | O(k) | O(1) / O(1) amortised / O(log k) | - |

## Usage
```python
from quantile_sketches import GKSketch, KLLSketch, TDigest, make_stream

data = make_stream("lognormal", 100_000, seed=0)
gk, kll, td = GKSketch(0.01), KLLSketch(200, seed=0), TDigest(100)
for s in (gk, kll, td):
    s.extend(data)
print(gk.quantile(0.5), kll.quantile(0.99), td.quantile(0.999))
```

## Results
Output of `python examples/demo.py` (n = 40,000; maximum normalised rank error over
99 quantiles; "items" is the number of retained tuples/items/centroids):

| Stream | Sketch | Items | Max rank error |
|--------|--------|------:|---------------:|
| uniform | GK eps=.01 | 73 | 0.00997 |
| uniform | KLL k=200 | 564 | 0.00412 |
| uniform | t-digest 100 | 59 | 0.00195 |
| lognormal | GK eps=.01 | 73 | 0.00997 |
| lognormal | KLL k=200 | 564 | 0.00397 |
| lognormal | t-digest 100 | 59 | 0.00150 |
| sorted | GK eps=.01 | 67 | 0.01000 |
| sorted | KLL k=200 | 564 | 0.00195 |
| sorted | t-digest 100 | 71 | 0.00000 |
| zipf | GK eps=.01 | 346 | 0.00910 |
| zipf | KLL k=200 | 564 | 0.00353 |
| zipf | t-digest 100 | 68 | 0.03445 |

GK never exceeds its guaranteed eps = 0.01. The t-digest is the most accurate on
continuous data and at the tail (p99.9 rank error 0.00025 versus 0.00455 for KLL on
lognormal data) but has no worst-case guarantee, and its interpolation is hurt by
heavily tied Zipf data. For 1,000,000 items and k = 10, Algorithm L used 317 random
draws against 999,990 for Algorithm R.

Run the tests with `python -m pytest -q` (25 tests).

## References
* M. Greenwald, S. Khanna, "Space-Efficient Online Computation of Quantile Summaries", SIGMOD 2001.
* Z. Karnin, K. Lang, E. Liberty, "Optimal Quantile Approximation in Streams", FOCS 2016.
* T. Dunning, O. Ertl, "Computing Extremely Accurate Quantiles Using t-Digests", 2019.
* J. Vitter, "Random Sampling with a Reservoir", ACM TOMS 1985.
* K.-H. Li, "Reservoir-Sampling Algorithms of Time Complexity O(n(1+log(N/n)))", ACM TOMS 1994.
* P. Efraimidis, P. Spirakis, "Weighted Random Sampling with a Reservoir", IPL 2006.

---

**Author:** Dr. Kainat Rizwan
