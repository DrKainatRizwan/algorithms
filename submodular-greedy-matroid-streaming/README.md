# Submodular Optimisation: Greedy, Matroid, Non-Monotone and Streaming Algorithms

## Overview

A set function is *submodular* when it has diminishing returns:
`f(A + e) - f(A) >= f(B + e) - f(B)` for all `A ⊆ B` and `e ∉ B`. Sensor
placement, data summarisation, coverage, influence and cut problems all have this
structure. This package implements the main algorithms for maximising such
functions from scratch in NumPy, together with tools that certify solution
quality.

| Module | Contents |
|--------|----------|
| `objectives` | weighted coverage, facility location, graph cut, log-determinant, each with an incremental gain oracle and a multilinear extension |
| `constraints` | uniform, partition and graphic matroids |
| `greedy` | greedy, lazy, stochastic, threshold, matroid and knapsack greedy; brute force, upper bound, curvature |
| `nonmonotone` | double greedy, random greedy, local search |
| `streaming` | Sieve-Streaming, GreeDi |
| `multilinear` | continuous greedy and pipage rounding |

## How it works

**Greedy.** Repeatedly add the element of largest marginal gain. For monotone `f`
and `|S| <= k` this is within `1 - 1/e` of optimal, and no polynomial number of
value queries can do better.

**Lazy greedy.** Gains can only shrink as `S` grows, so old gains are upper
bounds. They are kept in a max-heap and only the top entry is recomputed. The
output is that of plain greedy.

**Stochastic and threshold greedy** scan a random sample per round, or accept any
element above a geometrically decreasing threshold, losing an extra `eps`.

**Knapsack.** Greedy by gain per unit cost can be arbitrarily bad alone. Taking
the better of it and the best single item fixes this. Completing every 3-element
seed restores `1 - 1/e`.

**Continuous greedy.** The multilinear extension `F(x) = E f(R(x))` is followed
from zero towards the best basis of the current gradient. Pipage rounding then
uses convexity of `F` along `e_i - e_j` to reach an integral point without loss.
Coverage, facility location and cut have exact closed forms for `F`; the
log-determinant is estimated by sampling.

**Non-monotone.** Double greedy grows a set from empty and shrinks one from full
until they meet. Random greedy picks uniformly among the `k` best candidates.

**Streaming.** Sieve-Streaming guesses the optimum on a geometric grid and keeps
one thresholded solution per guess. GreeDi runs greedy on random shards and then
on the union of their answers.

**Certificates.** For monotone `f` and any `S`,
`OPT <= f(S) + sum of the k largest gains at S`, which gives an instance-specific
quality guarantee without knowing `OPT`.

## Complexity

`n` ground elements, `k` solution size, costs in gain queries.

| Algorithm | Queries | Extra space (element refs) | Guarantee |
|-----------|---------|----------------------------|-----------|
| greedy | O(nk) | O(k) | 1 - 1/e |
| lazy greedy | O(nk) worst case, usually near O(n) | O(n) | 1 - 1/e |
| stochastic greedy | O(n log 1/eps) | O(n) | 1 - 1/e - eps (expected) |
| threshold greedy | O((n/eps) log(n/eps)) | O(k) | 1 - 1/e - eps |
| matroid greedy | O(n·rank) | O(n) | 1/2 |
| knapsack, ratio + singleton | O(n²) | O(n) | 1 - 1/√e |
| knapsack, 3-seed enumeration | O(n⁵) | O(n) | 1 - 1/e |
| continuous greedy (T steps) | O(Tn) evaluations of F | O(n) | 1 - 1/e - o(1) |
| double greedy | O(n) evaluations of f | O(n) | 1/2 (expected), 1/3 (deterministic) |
| random greedy | O(nk) | O(n) | 1/e (expected) |
| local search | O(n³ log n / eps) evaluations of f | O(n) | 1/3 - eps/n |
| Sieve-Streaming | O((n log k)/eps) | O((k log k)/eps) | 1/2 - eps |
| GreeDi (m machines) | O(nk + mk²) | O(n + mk) | constant factor depending on min(m, k) |

A query costs O(items) for coverage, O(clients) for facility location, O(1) for
graph cut and log-determinant (the latter pays O(nk) per insertion). Cut and
log-determinant states use O(n) and O(nk) numeric memory respectively.

## Usage

```python
import submodular_opt as so

f = so.random_coverage(n=300, items=500, density=0.02, seed=7)
result = so.lazy_greedy(f, k=25)
print(result.value, result.queries)
print(result.value / so.upper_bound(f, result.selected, 25))  # certified ratio

matroid = so.PartitionMatroid([i % 3 for i in range(300)], [5, 5, 5])
x = so.continuous_greedy(f, matroid, steps=20)
chosen = so.pipage_round(f, matroid, x)
```

Run the tests and the demo from this directory:

```
python -m pytest -q
python examples/demo.py
```

## Results

Exemplar selection by facility location, 2000 points, `k = 30`, from
`examples/demo.py` (times depend on the machine):

| Method | Value | Gain queries | Time (ms) |
|--------|------:|-------------:|----------:|
| greedy | 1711.1 | 59565 | 292 |
| lazy greedy | 1711.1 | 6279 | 50 |
| stochastic greedy (eps 0.1) | 1701.9 | 4620 | 42 |
| threshold greedy (eps 0.1) | 1701.6 | 65875 | 319 |
| Sieve-Streaming (eps 0.2) | 1567.1 | 18490 | 87 |
| GreeDi (8 machines) | 1711.5 | 63285 | 400 |

- Lazy evaluation returns the greedy value with 9.5 times fewer queries.
- The data-dependent bound certifies the greedy set as at least 0.910 of optimal.
- On the 20-site sensor problem greedy matches the exhaustive optimum (11.9843).
- Max-cut on 16 vertices, ratio to optimum: local search 0.982, deterministic
  double greedy 0.898, randomised double greedy 0.870 (mean of 50 runs).
- Partition matroid: discrete greedy 1.000, continuous greedy `F` 0.984, after
  pipage rounding 0.995.
- Knapsack: 3-seed enumeration improves 244.0 to 250.0 at far higher cost.

Worst-case ratios are pessimistic on random instances; the tests check them
against brute-force optima.

## References

- G. Nemhauser, L. Wolsey, M. Fisher. An analysis of approximations for maximizing submodular set functions I. *Math. Programming*, 1978.
- M. Fisher, G. Nemhauser, L. Wolsey. An analysis of approximations for maximizing submodular set functions II. *Math. Programming Study*, 1978.
- M. Minoux. Accelerated greedy algorithms for maximizing submodular set functions. *Optimization Techniques*, 1978.
- M. Conforti, G. Cornuéjols. Submodular set functions, matroids and the greedy algorithm. *Discrete Applied Math.*, 1984.
- S. Khuller, A. Moss, J. Naor. The budgeted maximum coverage problem. *IPL*, 1999.
- M. Sviridenko. A note on maximizing a submodular set function subject to a knapsack constraint. *OR Letters*, 2004.
- H. Lin, J. Bilmes. Multi-document summarization via budgeted maximization of submodular functions. *NAACL*, 2010.
- U. Feige, V. Mirrokni, J. Vondrák. Maximizing non-monotone submodular functions. *FOCS*, 2007.
- J. Vondrák. Optimal approximation for the submodular welfare problem in the value oracle model. *STOC*, 2008.
- G. Calinescu, C. Chekuri, M. Pál, J. Vondrák. Maximizing a monotone submodular function subject to a matroid constraint. *SICOMP*, 2011.
- N. Buchbinder, M. Feldman, J. Naor, R. Schwartz. A tight linear time (1/2)-approximation for unconstrained submodular maximization. *FOCS*, 2012.
- N. Buchbinder, M. Feldman, J. Naor, R. Schwartz. Submodular maximization with cardinality constraints. *SODA*, 2014.
- A. Badanidiyuru, J. Vondrák. Fast algorithms for maximizing submodular functions. *SODA*, 2014.
- A. Badanidiyuru, B. Mirzasoleiman, A. Karbasi, A. Krause. Streaming submodular maximization. *KDD*, 2014.
- B. Mirzasoleiman, A. Karbasi, R. Sarkar, A. Krause. Distributed submodular maximization. *NeurIPS*, 2013.
- B. Mirzasoleiman, A. Badanidiyuru, A. Karbasi, J. Vondrák, A. Krause. Lazier than lazy greedy. *AAAI*, 2015.

---

**Author:** Dr. Kainat Rizwan
