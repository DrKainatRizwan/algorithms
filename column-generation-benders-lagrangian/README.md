# Decomposition Methods for Large-Scale Optimisation

Column generation, branch-and-price, Benders decomposition, Lagrangian relaxation and
Dantzig-Wolfe reformulation, written from scratch on NumPy, including the LP and MIP
solvers underneath them.

## Overview

Many optimisation problems are too large or too weakly formulated to solve as written,
but have structure: a huge set of implicit columns, a few "complicating" variables, or a
few "complicating" constraints. Each case has a matching decomposition.

| Module | Contents |
|--------|----------|
| `simplex.py` | Two-phase revised simplex returning duals, Farkas certificates and unbounded rays |
| `mip.py` | Best-first branch-and-bound |
| `knapsack.py` | Bounded knapsack DP and knapsack with conflicts |
| `cutting_stock.py` | Gilmore-Gomory column generation, Wentges smoothing, rounding, Ryan-Foster branch-and-price |
| `benders.py` | Single-cut and multi-cut Benders, Magnanti-Wong cuts, LP warm start, extensive form |
| `assignment.py` | Lagrangian subgradient method, repair heuristic, Dantzig-Wolfe for generalised assignment |

## How it works

**Column generation.** Cutting stock is `min 1'λ  s.t.  Aλ >= d, λ >= 0`, with one column
per feasible cutting pattern. A restricted master holds a few columns; its duals `π` define
the pricing problem `z = max π'a` over patterns `a`. A column with `z > 1` improves the
master. At every step `d'π / max(1, z)` is a valid lower bound (Farley). Smoothing prices at
a blend of the best-bound duals and the current duals to damp oscillation.

**Branch-and-price.** For bin packing, a fractional master has a pair of items whose total
co-occurrence is strictly between 0 and 1. One child merges the pair and the other declares
a conflict, so pricing remains a knapsack problem.

**Benders.** For `min f'y + Σ p_s Q_s(y)` with binary `y`, each recourse LP dual `π` gives the
cut `θ_s >= π'(h_s - T_s y)`. An infeasible recourse problem gives a Farkas ray `r` and the
cut `r'(h_s - T_s y) <= 0`. When the dual is degenerate, the Magnanti-Wong auxiliary LP
selects the cut that is strongest at an interior core point.

**Lagrangian and Dantzig-Wolfe.** Dualising the constraints "each job is assigned once"
leaves `L(u) = Σ u_j + Σ_i min (c_i - u)'x_i` over each agent's knapsack. `L` is concave and
piecewise linear. It is maximised by Polyak-step subgradient ascent, or exactly by column
generation on agent schedules. By Geoffrion's theorem the two optima coincide, and are at
least as strong as the LP relaxation because the knapsack lacks the integrality property.

## Complexity

| Component | Time | Space |
|-----------|------|-------|
| Simplex pivot (`m` rows, `n` columns) | `O(mn + m^2)` | `O(mn)` |
| Bounded knapsack (capacity `W`, bounds `b_i`) | `O(W Σ log b_i)` | same |
| Column generation iteration | master pivots + one knapsack | `O(m · columns)` |
| Benders iteration | `S` recourse LPs + one master MIP | `O(cuts · (n + S))` |
| Subgradient iteration (`m` agents, `n` jobs) | `O(mnC)`, plus repair | `O(nC)` |

Simplex, the master MIPs and branch-and-price are exponential in the worst case.

## Usage

```python
from large_scale_decomposition import (cutting_stock_lp, branch_and_price,
                                       facility_location_instance, benders)

cg = cutting_stock_lp([45, 36, 31, 14], [97, 610, 395, 211], 100, smoothing=0.5)
print(cg.lp_value, cg.lower_bound)

print(branch_and_price([5, 4, 4, 3, 2, 2], 10).bins)

problem = facility_location_instance(facilities=8, customers=10, scenarios=8, seed=4)
result = benders(problem, pareto=True)
print(result.objective, result.y)
```

Run the tests with `python -m pytest -q` and the demo with `python examples/demo.py`.

## Results

Output of the demo (timings depend on the machine).

**Cutting stock**, 29 widths, roll length 1000. The rounded plan uses 308 rolls, matching
the lower bound, so it is optimal.

| Smoothing | Iterations | LP value | Seconds |
|-----------|-----------|----------|---------|
| 0.0 | 74 | 307.313 | 0.39 |
| 0.5 | 67 | 307.313 | 0.33 |
| 0.8 | 63 | 307.313 | 0.29 |

**Bin packing** on triplet instances, where first-fit-decreasing wastes bins.

| Items | FFD | Optimal | Nodes | Seconds |
|-------|-----|---------|-------|---------|
| 15 | 6 | 5 | 5 | 0.08 |
| 18 | 7 | 6 | 1 | 0.07 |
| 24 | 10 | 8 | 7 | 0.29 |

**Stochastic facility location**, 8 sites, 10 customers, 8 scenarios.

| Variant | Iterations | Cuts | Objective | Seconds |
|---------|-----------|------|-----------|---------|
| single-cut | 5 | 12 | 667.48 | 0.36 |
| multi-cut | 5 | 40 | 667.48 | 0.58 |
| multi-cut + Pareto | 5 | 40 | 667.48 | 0.64 |
| multi-cut + warm LP | 7 | 56 | 667.48 | 0.97 |

On an instance this small the enhancements do not pay for themselves: all variants agree,
and the plain versions are fastest.

**Generalised assignment** (agents x jobs).

| Size | LP bound | Subgradient | Dantzig-Wolfe | Heuristic | Gap % |
|------|----------|-------------|---------------|-----------|-------|
| 3x15 | 467.98 | 475.89 | 476.00 | 480 | 0.83 |
| 5x30 | 848.95 | 861.15 | 861.26 | 867 | 0.58 |
| 5x50 | 1442.50 | 1445.86 | 1445.90 | 1460 | 0.96 |

## Limitations

The simplex keeps a dense basis inverse and every master is re-solved from scratch, so the
code suits instances with hundreds of rows, not industrial sizes. Benders assumes binary
first-stage variables and non-negative recourse costs.

## References

- G. B. Dantzig and P. Wolfe, "Decomposition principle for linear programs", *Operations Research* 8, 1960.
- P. C. Gilmore and R. E. Gomory, "A linear programming approach to the cutting-stock problem", *Operations Research* 9, 1961.
- J. F. Benders, "Partitioning procedures for solving mixed-variables programming problems", *Numerische Mathematik* 4, 1962.
- A. M. Geoffrion, "Lagrangean relaxation for integer programming", *Mathematical Programming Study* 2, 1974.
- M. Held, P. Wolfe and H. P. Crowder, "Validation of subgradient optimization", *Mathematical Programming* 6, 1974.
- D. M. Ryan and B. A. Foster, "An integer programming approach to scheduling", in *Computer Scheduling of Public Transport*, 1981.
- T. L. Magnanti and R. T. Wong, "Accelerating Benders decomposition", *Operations Research* 29, 1981.
- P. Wentges, "Weighted Dantzig-Wolfe decomposition for linear mixed-integer programming", *International Transactions in Operational Research* 4, 1997.
- D. McDaniel and M. Devine, "A modified Benders' partitioning algorithm for mixed integer programming", *Management Science* 24, 1977.

---

**Author:** Dr. Kainat Rizwan
