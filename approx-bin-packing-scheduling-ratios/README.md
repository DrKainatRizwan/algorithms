# Approximation Algorithms: Bin Packing, Scheduling, Knapsack and Covering with Empirical Ratio Verification

## Overview
A from-scratch suite of classical approximation algorithms, each paired with an exact solver so the proven worst-case guarantee can be checked against measured behaviour:

- **Bin packing:** Next Fit, First Fit (segment tree), Best Fit, FFD, BFD; L1 and Martello-Toth L2 lower bounds; exact branch-and-bound.
- **Makespan scheduling (P||Cmax):** Graham list scheduling, LPT, MULTIFIT; exact branch-and-bound; tight worst-case families.
- **Knapsack:** exact DP, density greedy (1/2), Ibarra-Kim FPTAS.
- **Covering:** matching-based 2-approximate vertex cover, greedy H_n-approximate (weighted) set cover, with exact enumerators.

## How it works
- *Next Fit* keeps one open bin (ratio 2). *First Fit* places each item in the leftmost bin that fits; a max segment tree over residual capacities finds it in O(log n) (ratio 17/10). *FFD* sorts first (11/9 OPT + 6/9).
- *L2* bound: for each threshold alpha, items above C-alpha need their own bins, items in (C/2, C-alpha] too, and small items must fit in the slack or open extra bins.
- *List scheduling* assigns each job to the least-loaded machine (2 - 1/m); *LPT* sorts first (4/3 - 1/(3m)); *MULTIFIT* binary-searches the bin capacity at which FFD uses at most m bins (13/11).
- *FPTAS*: values are scaled by K = eps*vmax/n and a profit-indexed DP finds the minimum weight per scaled profit, giving at least (1-eps)OPT.
- *Vertex cover*: both endpoints of every edge of a maximal matching. *Set cover*: repeatedly pick the best cost per newly covered element.

## Complexity
| Algorithm | Time | Space |
|---|---|---|
| Next Fit | O(n) | O(n) |
| First Fit / FFD | O(n log n) | O(n) |
| Best Fit / BFD | O(n * bins) | O(n) |
| List scheduling / LPT | O(n log m) (+ sort) | O(n) |
| MULTIFIT | O(k n log n) | O(n) |
| Knapsack DP | O(nW) | O(nW) |
| FPTAS | O(n^3 / eps) | O(n^3 / eps) |
| Vertex cover | O(E) | O(V) |
| Greedy set cover | O(sets * picks) | O(total set size) |

## Usage
```python
from approx_suite import first_fit_decreasing, optimal_bins, lpt, optimal_makespan, makespan

items = [0.4, 0.4, 0.2, 0.4, 0.4, 0.2]
print(len(first_fit_decreasing(items)), optimal_bins(items))   # 2 2

jobs = [7.0, 5, 4, 4, 3, 3, 2]
print(makespan(jobs, lpt(jobs, 3)), optimal_makespan(jobs, 3))
```
Run `python -m pytest -q` for the tests and `python examples/demo.py` for the demo.

## Results (from `examples/demo.py`)
Random instances, 12 items, 60 trials, ratio against the exact optimum:

| Algorithm | Mean | Worst |
|---|---|---|
| Next Fit | 1.183 | 1.500 |
| First Fit | 1.069 | 1.250 |
| FFD | 1.025 | 1.250 |
| BFD | 1.021 | 1.250 |
| List scheduling (m=3) | 1.103 | 1.268 |
| LPT (m=3) | 1.017 | 1.063 |
| MULTIFIT (m=3) | 1.006 | 1.031 |

Tight families: list scheduling reaches 2m-1 vs OPT m (3/2, 5/3, 7/4 for m=2,3,4); LPT reaches 4m-1 vs 3m. For 20,000 items, FFD uses 8010 bins against an L2 bound of 7983 in 0.11 s (First Fit 8230, Next Fit 10576). The FPTAS matched the optimum (6996) at eps = 0.5, 0.2 and 0.05 on a 25-item instance.

## References
- Garey & Johnson, *Computers and Intractability*, 1979.
- Johnson, Demers, Ullman, Garey, Graham, "Worst-case performance bounds for simple one-dimensional packing algorithms", SIAM J. Comput. 1974.
- Graham, "Bounds on multiprocessing timing anomalies", SIAM J. Appl. Math. 1969.
- Coffman, Garey, Johnson, "An application of bin-packing to multiprocessor scheduling", SIAM J. Comput. 1978.
- Martello & Toth, *Knapsack Problems*, 1990.
- Ibarra & Kim, "Fast approximation algorithms for the knapsack and sum of subset problems", JACM 1975.
- Vazirani, *Approximation Algorithms*, 2001.

---

**Author:** Dr. Kainat Rizwan
