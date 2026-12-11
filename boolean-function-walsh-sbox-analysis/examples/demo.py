"""Demo: spectra, bent functions, algebraic immunity and S-box tables."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from boolfn_lab import *
from boolfn_lab.construct import majority, random_balanced
from boolfn_lab.sbox import min_component_ai, sbox_degree
from boolfn_lab.transforms import walsh_spectrum, wht_naive


def show(name, f):
    p = profile(f)
    print(f"{name:<26} n={p.n} deg={p.degree} NL={p.nonlinearity:<3} bal={str(p.balanced):<5} "
          f"res={p.resiliency:<2} AI={p.algebraic_immunity} AIND={p.absolute_indicator}")


print("== Boolean function profiles ==")
rng = np.random.default_rng(0)
show("inner-product bent", inner_product_bent(8))
show("Maiorana-McFarland bent", maiorana_mcfarland_bent(8, seed=1))
show("majority(7)", majority(7))
show("1-resilient MM (5+3)", maiorana_mcfarland_resilient(5, 3, 1))
show("random balanced", random_balanced(8, rng))
for n, it in ((6, 300), (8, 600)):
    show(f"hill-climbed balanced", hill_climb_balanced(n, iterations=it, seed=3, restarts=2))

print("\n== Fast WHT vs naive (n=10) ==")
v = 1 - 2 * rng.integers(0, 2, 1 << 10)
from boolfn_lab.transforms import wht
t0 = time.perf_counter(); a = wht(v); t1 = time.perf_counter()
b = wht_naive(v); t2 = time.perf_counter()
print(f"fast {1e3*(t1-t0):.2f} ms, naive {1e3*(t2-t1):.1f} ms, equal={np.array_equal(a, b)}")

print("\n== Nonlinearity statistics over 200 random 8-var functions ==")
nls = [nonlinearity(rng.integers(0, 2, 256).astype(np.uint8)) for _ in range(200)]
print(f"mean={np.mean(nls):.1f} max={max(nls)} (bent bound is 120)")

print("\n== S-boxes ==")
for name, s in (("inverse GF(2^4)", inverse_sbox(4)), ("inverse GF(2^5)", inverse_sbox(5)),
                ("gold x^3 GF(2^5)", gold_sbox(5, 1)), ("AES", aes_sbox())):
    print(f"{name:<18} NL={sbox_nonlinearity(s):<3} DU={differential_uniformity(s)} "
          f"deg={sbox_degree(s)} min-AI={min_component_ai(s) if len(s) <= 64 else 'n/a'}")
d = ddt(aes_sbox())
print("AES DDT value histogram (a != 0):", {int(k): int(v) for k, v in zip(*np.unique(d[1:], return_counts=True))})
