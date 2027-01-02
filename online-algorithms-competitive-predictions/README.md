# Online Algorithms: Competitive Analysis and Learning-Augmented Predictions

## Overview

An online algorithm must commit to decisions before seeing the rest of its input. Its
quality is the **competitive ratio**: its cost (or reward) relative to a clairvoyant
optimum. This project implements classical online algorithms for five problem families
in Python and NumPy, each measured against an exact offline optimum, together with
*learning-augmented* variants that use possibly wrong predictions.

| Module | Online rules | Offline benchmark |
|--------|--------------|-------------------|
| `ski_rental` | break-even, optimal randomised, predictive (deterministic and randomised) | closed form |
| `paging` | LRU, FIFO, Marker, blind oracle, predictive marker, expert combination | Belady |
| `kserver` | work function algorithm, double coverage, greedy | work-function dynamic programme |
| `selection` | secretary, k-choice secretary, prophet thresholds, one-way trading | exact expectations |
| `matching` | RANKING, random greedy, water filling, AdWords (greedy, MSVV) | augmenting paths |

## How it works

**Ski rental.** Buying after paying about `b` in rent costs at most `2 - 1/b` times the
optimum. Randomising the buy day with geometric weights improves this to
`1 / (1 - (1-1/b)^b)`, which tends to `e/(e-1)`. With a predicted season length, a trust
parameter `lam` trades *consistency* (good predictions) against *robustness* (bad ones).

**Paging.** Belady evicts the page requested furthest in the future. The blind oracle does
the same with predicted times. The predictive marker works in marking phases and follows
predictions only while an eviction chain is shorter than `H_k`, then evicts at random.
`FollowTheBetter` simulates two policies and imitates the one with fewer faults.

**k-server.** The work function `w_t(C)` is the cheapest cost of serving `t` requests and
ending in configuration `C`:
`w_t(C) = min_{y in C} w_{t-1}(C - y + r_t) + d(r_t, y)`.
Its minimum is the offline optimum. The online WFA moves the server that minimises
`w_t(new) + distance`. Double coverage moves both neighbouring servers towards a request.

**Selection.** The secretary rule observes about `n/e` candidates, then takes the first
record. A threshold of `E[max]/2` earns at least half of what a prophet earns. One-way
trading converts currency only at new price highs, just enough to keep the ratio `r`
solving `r = ln((M/m - 1)/(r - 1))`.

**Matching.** RANKING draws one random priority order and is `(1 - 1/e)`-competitive.
Water filling is its fractional counterpart. MSVV discounts a bid by
`1 - exp(spent_fraction - 1)`, balancing bid size against remaining budget.

## Complexity

`n` requests or arrivals, cache or server count `k`, `N` metric points, `E` edges.

| Algorithm | Time | Space |
|-----------|------|-------|
| Ski rental expected cost | O(b / lam) | O(b / lam) |
| LRU, FIFO, blind oracle (linear victim scan) | O(nk) | O(k + pages) |
| Marking policies (sorted pool) | O(n k log k) | O(k + pages) |
| Work function and offline k-server | O(n C(N,k) k) | O(N C(N,k) k) |
| Double coverage, greedy | O(nk) | O(k) |
| Secretary rule | O(n) | O(1) besides input |
| Expected maximum, support size S, m variables | O(m S s) for s values per variable | O(S) |
| Online matching rules | O(E), water filling O(E log d) | O(V) |
| Kuhn maximum matching | O(VE) | O(V) |

## Usage

```python
import numpy as np
from online_competitive import paging, ski_rental

rng = np.random.default_rng(0)
requests = paging.zipf_requests(5000, pages=50, exponent=0.9, rng=rng)
predictions = paging.noisy_predictions(requests, sigma=0.5, rng=rng)

policy = paging.PredictiveMarker(10, predictions, rng)
print(paging.run(policy, requests) / paging.belady(requests, 10))

dist = ski_rental.predictive_randomized(b=100, prediction=250, lam=0.5)
print(ski_rental.expected_cost(dist, days=300, b=100))
```

```bash
python -m pytest -q
python examples/demo.py
```

## Results

Output of `examples/demo.py` (seeded; about 1.5 s).

**Ski rental, b = 100.** Worst case: break-even 1.990, randomised 1.577. Mean ratio with
Gaussian prediction noise, `lam = 0.5`:

| noise sigma | 0 | 25 | 100 | 400 |
|-------------|---|----|-----|-----|
| deterministic | 1.371 | 1.386 | 1.450 | 1.672 |
| randomised | 1.239 | 1.251 | 1.358 | 1.566 |

**Paging, k = 10**, 20 000 drifting Zipf requests (faults / OPT): LRU 1.694, FIFO 1.831,
Marker 1.750.

| prediction noise | 0 | 0.5 | 1.0 | 3.0 | inverted |
|------------------|---|-----|-----|-----|----------|
| blind oracle | 1.000 | 1.075 | 1.253 | 1.835 | 2.870 |
| predictive marker | 1.461 | 1.511 | 1.565 | 1.665 | 2.167 |
| follow-the-better | 1.001 | 1.076 | 1.254 | 1.696 | 1.694 |

The predictive marker limits the damage of bad predictions but pays for that caution when
they are good. Combining LRU with the blind oracle does better on this workload.

**3-server on a line**, 2000 uniform requests: WFA 1.162, double coverage 2.042, greedy
1.094. Greedy wins on benign random input, yet on an alternating two-point sequence it
reaches 111 times the optimum, against 3.0 for double coverage (the bound `k * OPT + c`
includes an additive constant, visible because OPT is tiny there).

**Stopping.** Secretary success at n = 1000 is 0.3682. The k-choice value ratio rises from
0.636 (k = 1) to 0.669, 0.826 and 0.899 (k = 4, 16, 64). On ten random variables the
half-max threshold earns 0.665 of the prophet and backward induction 0.984. One-way
trading on a rising market in [1, 16] attains its bound of 2.383.

**Matching**, upper-triangular graph with n = 300: RANKING 0.634, random greedy 0.632,
water filling 0.633. AdWords with 20 bidders: greedy 0.500, MSVV 0.646.

## References

1. A. Borodin and R. El-Yaniv, *Online Computation and Competitive Analysis*, Cambridge University Press, 1998.
2. A. Karlin, M. Manasse, L. McGeoch, S. Owicki, "Competitive randomized algorithms for non-uniform problems", *Algorithmica*, 1994.
3. M. Purohit, Z. Svitkina, R. Kumar, "Improving online algorithms via ML predictions", *NeurIPS*, 2018.
4. T. Lykouris and S. Vassilvitskii, "Competitive caching with machine learned advice", *ICML*, 2018.
5. L. Belady, "A study of replacement algorithms for a virtual-storage computer", *IBM Systems Journal*, 1966.
6. A. Fiat et al., "Competitive paging algorithms", *Journal of Algorithms*, 1991.
7. A. Blum and C. Burch, "On-line learning and the metrical task system problem", *Machine Learning*, 2000.
8. E. Koutsoupias and C. Papadimitriou, "On the k-server conjecture", *Journal of the ACM*, 1995.
9. M. Chrobak, H. Karloff, T. Payne, S. Vishwanathan, "New results on server problems", *SIAM J. Discrete Mathematics*, 1991.
10. R. Kleinberg, "A multiple-choice secretary algorithm with applications to online auctions", *SODA*, 2005.
11. E. Samuel-Cahn, "Comparison of threshold stop rules and maximum for independent nonnegative random variables", *Annals of Probability*, 1984.
12. R. Kleinberg and S. M. Weinberg, "Matroid prophet inequalities", *STOC*, 2012.
13. R. El-Yaniv, A. Fiat, R. Karp, G. Turpin, "Optimal search and one-way trading online algorithms", *Algorithmica*, 2001.
14. R. Karp, U. Vazirani, V. Vazirani, "An optimal algorithm for on-line bipartite matching", *STOC*, 1990.
15. A. Mehta, A. Saberi, U. Vazirani, V. Vazirani, "AdWords and generalized online matching", *Journal of the ACM*, 2007.

---

**Author:** Dr. Kainat Rizwan
