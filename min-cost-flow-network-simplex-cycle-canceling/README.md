# Minimum-Cost Flow: Successive Shortest Paths, Cycle Canceling and Network Simplex

## Overview

Three classical exact algorithms for the integer minimum-cost flow problem, written from scratch with the standard library only:

- **Successive shortest paths (SSP)** with Johnson potentials and Dijkstra.
- **Cycle canceling**, both with arbitrary Bellman-Ford cycles and with Goldberg-Tarjan minimum-mean cycles (Karp's algorithm).
- **Primal network simplex** on a strongly feasible spanning tree with big-M artificial arcs.

An independent optimality certificate (feasibility plus absence of negative residual cycles) validates every result, and helpers build assignment, transportation and min-cost max-flow instances.

## How it works

Given arcs with capacities `u`, costs `c` and node supplies `b` (sum zero), find a flow `x` with `0 <= x <= u`, conservation at each node, minimising `c.x`.

- **SSP** keeps a pseudo-flow that is always optimal for its value. A super source and sink are added; each round Dijkstra on reduced costs `c + pi(u) - pi(v)` finds a cheapest augmenting path, potentials are updated by the distances, and the path's bottleneck is pushed. Initial potentials come from Bellman-Ford, so negative costs work provided there is no negative cycle.
- **Cycle canceling** first obtains any feasible flow by max-flow, then repeatedly finds a negative cycle in the residual graph and saturates it. Choosing the minimum-mean cycle gives a strongly polynomial bound.
- **Network simplex** maintains a spanning tree of basic arcs. Non-tree arcs sit at their lower or upper bound. A non-tree arc with a violating reduced cost enters; flow is pushed around the cycle it closes; the blocking arc leaves (last-blocking-arc tie-break keeps the tree strongly feasible, which prevents cycling) and the subtree is re-rooted. Pivot rules: Dantzig and cyclic first-eligible. If artificial arcs retain flow at termination, the instance is infeasible.

## Complexity

| Algorithm | Time | Space |
|-----------|------|-------|
| SSP | O(F m log n), F = total supply | O(n + m) |
| Cycle canceling (Bellman-Ford) | O(n m) per cycle, pseudo-polynomial count | O(n + m) |
| Cycle canceling (min-mean) | O(n m) per cycle, O(n m^2 log(nC)) cycles | O(n^2) for Karp's table |
| Network simplex | O(n) per pivot here (potentials recomputed), pivots exponential worst-case but few in practice | O(n + m) |

## Usage

```python
from min_cost_flow import MinCostFlowProblem, network_simplex, ssp, is_optimal

p = MinCostFlowProblem(4)
p.add_arc(0, 1, 4, 2)
p.add_arc(0, 2, 2, 2)
p.add_arc(1, 2, 2, 1)
p.add_arc(1, 3, 3, 3)
p.add_arc(2, 3, 5, 1)
p.set_supply(0, 4)
p.set_supply(3, -4)

result = network_simplex.solve(p)
print(result.cost, result.flow)      # 14 [...]
assert is_optimal(p, result.flow)
```

Run `python examples/demo.py` for the full demo and `python -m pytest -q` for the tests (51 tests).

## Results

From `examples/demo.py` (mean of 3 seeds, pure Python, time in ms):

| Instance | Solver | Iterations | ms |
|----------|--------|-----------:|---:|
| Random cyclic, n=40, m=200 | SSP | 61 | 3.0 |
| | Cycle canceling | 20 | 18.2 |
| | Cycle canceling (min-mean) | 17 | 42.4 |
| | Network simplex (Dantzig) | 94 | 2.2 |
| | Network simplex (first eligible) | 249 | 2.1 |
| Random DAG, negative costs, n=40 | SSP | 89 | 4.1 |
| | Cycle canceling | 41 | 36.2 |
| | Cycle canceling (min-mean) | 30 | 69.0 |
| | Network simplex (Dantzig) | 113 | 2.4 |
| | Network simplex (first eligible) | 286 | 2.2 |

All solvers return identical optimal costs (3558 and 2223 summed over the seeds), and an 8x8 assignment matches exhaustive permutation search (cost 43). Min-mean canceling needs the fewest cancellations but each is the most expensive.

## References

- R. K. Ahuja, T. L. Magnanti, J. B. Orlin, *Network Flows: Theory, Algorithms, and Applications*, Prentice Hall, 1993.
- A. V. Goldberg, R. E. Tarjan, "Finding minimum-cost circulations by canceling negative cycles", *J. ACM* 36(4), 1989.
- R. M. Karp, "A characterization of the minimum cycle mean in a digraph", *Discrete Mathematics* 23, 1978.
- J. B. Orlin, "A polynomial time primal network simplex algorithm for minimum cost flows", *Math. Programming* 78, 1997.
- W. H. Cunningham, "A network simplex method", *Math. Programming* 11, 1976.

---

**Author:** Dr. Kainat Rizwan
