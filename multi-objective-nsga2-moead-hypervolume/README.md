# Multi-Objective Evolutionary Optimisation: NSGA-II, MOEA/D and Hypervolume Indicators

## Overview
From-scratch NumPy implementations of two classic multi-objective evolutionary algorithms, together with the
indicators used to compare them: exact hypervolume (2-D sweep and N-D slicing), a Monte-Carlo hypervolume estimator,
generational distance (GD), inverted generational distance (IGD) and Schott's spacing. Benchmarks are ZDT1-3 and DTLZ2.

## How it works
- **Non-dominated sorting** (`pareto.py`): Deb's fast sort partitions the population into fronts F1, F2, ... using a
  dominance matrix. **Crowding distance** measures the normalised cuboid around each point in its front.
- **NSGA-II** (`nsga2.py`): binary tournament on (rank, crowding), simulated binary crossover and polynomial mutation
  (`operators.py`), then elitist truncation of parents + offspring by front and crowding distance.
- **MOEA/D** (`moead.py`): a simplex-lattice of weight vectors turns the problem into scalar Tchebycheff subproblems
  that share solutions with their nearest weight neighbours; offspring come from differential-evolution recombination.
- **Hypervolume** (`hypervolume.py`): exact 2-D sweep, and recursive slicing (HSO) on the last objective for higher dimensions.

## Complexity
- Non-dominated sort: O(M N^2) time, O(N^2) memory (vectorised dominance matrix). NSGA-II generation: O(M N^2).
- MOEA/D generation: O(N (T + M)) scalar updates for neighbourhood size T, plus O(N) evaluations.
- Hypervolume: O(N log N) in 2-D; worst case O(N^(M-1)) for the slicing method; MC estimate is O(S N M).

## Usage
```python
import numpy as np
from pareto_evolution import zdt1, nsga2, moead, hypervolume, igd

prob = zdt1(30)
res = nsga2(prob, pop_size=100, generations=250, seed=0)
print(igd(res.front(), prob.front(200)), hypervolume(res.front(), np.array([1.1, 1.1])))
```

Run the tests with `python -m pytest -q` and the demo with `python examples/demo.py`.

## Results
Population 100, 250 generations (MOEA/D: 99 divisions in 2-D; 12 divisions and 100 generations on DTLZ2), seed 0:

```
problem  algo           IGD        HV  HV(true)   spacing    sec
ZDT1     NSGA-II     0.1278    0.6732    0.8732    0.0111    0.7
ZDT1     MOEA/D      0.0101    0.8582    0.8732    0.0087    1.8
ZDT2     NSGA-II     0.2580    0.2585    0.5400    0.0033    0.8
ZDT2     MOEA/D      0.0120    0.5144    0.5400    0.0063    1.8
ZDT3     NSGA-II     0.1265    0.9948    1.3301    0.0083    0.8
ZDT3     MOEA/D      0.0548    1.2182    1.3301    0.0223    1.8
DTLZ2    NSGA-II     0.0966    0.6663    0.7231    0.0379    0.8
DTLZ2    MOEA/D      0.0805    0.6837    0.7231    0.0621    0.8
```

MOEA/D converges faster per generation on the 30-variable ZDT problems here, while NSGA-II is cheaper per
generation and gives more even spacing; on ZDT2 (concave front) NSGA-II has not yet filled the front at this budget.

## References
- K. Deb, A. Pratap, S. Agarwal, T. Meyarivan, "A fast and elitist multiobjective genetic algorithm: NSGA-II", IEEE TEC, 2002.
- Q. Zhang, H. Li, "MOEA/D: A multiobjective evolutionary algorithm based on decomposition", IEEE TEC, 2007.
- E. Zitzler, K. Deb, L. Thiele, "Comparison of multiobjective evolutionary algorithms: empirical results", Evol. Comput., 2000.
- K. Deb, L. Thiele, M. Laumanns, E. Zitzler, "Scalable test problems for evolutionary multiobjective optimization" (DTLZ), 2005.
- L. While, P. Hingston, L. Barone, S. Huband, "A faster algorithm for calculating hypervolume", IEEE TEC, 2006.

---

**Author:** Dr. Kainat Rizwan
