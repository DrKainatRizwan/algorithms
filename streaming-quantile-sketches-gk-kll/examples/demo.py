"""Compare GK, KLL and t-digest on several stream shapes."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quantile_sketches import (GKSketch, KLLSketch, TDigest, ReservoirL, ReservoirR,
                               make_stream, evaluate_rank_error, rank_of)

N = 40000
print(f"stream length n = {N}")
print(f"{'stream':10s} {'sketch':12s} {'items':>6s} {'max rank err':>13s} {'secs':>6s}")
for kind in ("uniform", "lognormal", "sorted", "zipf"):
    data = make_stream(kind, N, seed=1)
    for name, mk in (("GK eps=.01", lambda: GKSketch(0.01)),
                     ("KLL k=200", lambda: KLLSketch(200, seed=0)),
                     ("t-digest 100", lambda: TDigest(100))):
        s = mk()
        t0 = time.perf_counter()
        s.extend(data)
        dt = time.perf_counter() - t0
        err = evaluate_rank_error(s.quantile, data)
        print(f"{kind:10s} {name:12s} {s.size:6d} {err:13.5f} {dt:6.2f}")

data = make_stream("lognormal", N, seed=2)
srt = np.sort(data)
print("\ntail accuracy on lognormal data (rank error at p99.9):")
for name, s in (("KLL k=200", KLLSketch(200, seed=0)), ("t-digest 100", TDigest(100))):
    s.extend(data)
    q = s.quantile(0.999)
    print(f"  {name:12s} {abs(rank_of(srt, q) / N - 0.999):.5f}")

print("\nreservoir sampling of 1,000,000 items, k=10 (random draws used):")
rl = ReservoirL(10, seed=0)
rl.extend(range(1_000_000))
print(f"  Algorithm L: {rl.rng_calls} draws; Algorithm R would use 999990")
