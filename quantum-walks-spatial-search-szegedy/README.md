# Quantum Walks: Coined, Continuous-Time and Szegedy Walks for Spatial Search

## Overview

From-scratch NumPy implementations of the three standard quantum-walk models and their
use for finding marked vertices on graphs, each set against the classical random walk.

| Module | Contents |
|--------|----------|
| `graphs` | Compressed arc-list graphs: complete, cycle, path, hypercube, torus |
| `classical` | Transition matrices, stationary laws, spectral gap, hitting times |
| `coined` | Line walk, matrix-free flip-flop walk with Grover/oracle coins, limiting distributions |
| `continuous` | Lanczos `exp(-iHt)v`, spectral evolution, Childs–Goldstone search |
| `szegedy` | Quantised Markov chains, spectrum theorem, quantum hitting time |
| `analysis` | Power-law fits, restart cost, decoherent walks |

## How it works

**Coined walk.** Amplitudes live on directed arcs. One step is `U = S C`: the coin `C`
mixes the arcs leaving each vertex with the Grover operator `2|s><s| - I`, and the
flip-flop shift `S` sends `(u,v)` to `(v,u)`. Marked vertices use `-I` instead. Starting
from the uniform superposition, amplitude concentrates on the marked vertex.

**Continuous-time walk.** The state evolves under `H = -γA - |w><w|`. Search works when
`γ` is tuned so that the uniform state and `|w>` hybridise. For vertex-transitive graphs
the critical value is `γ* = (1/N) Σ_{k≠0} 1/E_k` over Laplacian energies `E_k`. The
propagator is applied with an adaptive Lanczos method that needs only matrix–vector
products.

**Szegedy walk.** For a chain `P`, define `|ψ_x> = |x> Σ_y √P(x,y) |y>`. The step is
`W = R_B R_A`, a product of reflections about `span{ψ_x}` and its register-swapped copy.
On the invariant subspace its eigenphases are `±2 arccos λ`, where `λ` runs over the
eigenvalues of the discriminant `D(x,y) = √(P(x,y) P(y,x))`. The square root of the
spectral gap therefore appears directly in the phase gap. Hitting time is the first `T`
at which the time-averaged `‖W'^t φ − φ‖²` reaches `1 − |M|/N`, with `W'` built from the
absorbing chain.

**Decoherence.** Position measurements at rate `p` are modelled on the density matrix,
interpolating between ballistic (`p = 0`) and diffusive (`p = 1`) spreading.

## Complexity

`N` vertices, `m` edges, `T` steps, Krylov dimension `k`.

| Operation | Time | Space |
|-----------|------|-------|
| Coined step | O(m) | O(m) |
| Lanczos sub-step | O(k(N+m) + k²N + k³) | O(kN) |
| Spectral continuous walk | O(N³) once, O(N²) per time | O(N²) |
| Szegedy step | O(N²) | O(N²) |
| Coined limiting distribution | O(m³) | O(m²) |
| Density-matrix step | O(N³) | O(N²) |
| Classical hitting times | O(N³) | O(N²) |

## Usage

```python
from quantum_walk_search import CoinedWalk, SpatialSearch, hypercube_graph, hypercube_critical_gamma
import numpy as np

g = hypercube_graph(10)
steps, success = CoinedWalk(g, marked=[5]).first_peak(200)

search = SpatialSearch(g, marked=5, gamma=hypercube_critical_gamma(10))
curve = search.success_curve(np.linspace(0, 100, 101))
```

Run the tests with `python -m pytest -q` and the demo with `python examples/demo.py`.

## Results

Output of the demo (deterministic; about 2 s on the test machine).

**Line walk, standard deviation**

| steps | quantum | classical |
|------:|--------:|----------:|
| 25 | 13.55 | 5.00 |
| 100 | 54.12 | 10.00 |
| 400 | 216.48 | 20.00 |

**Coined hypercube search** (steps to first peak scale as `N^0.538`)

| N | steps | success |
|--:|------:|--------:|
| 64 | 8 | 0.412 |
| 256 | 18 | 0.434 |
| 1024 | 38 | 0.435 |
| 4096 | 75 | 0.448 |

**2D torus, expected cost with measure-and-restart** (fitted exponents 0.695 quantum,
1.166 classical; the logarithmic factors inflate both above 0.5 and 1)

| N | stop at | quantum cost | classical hitting time |
|--:|--------:|-------------:|-----------------------:|
| 64 | 8 | 33.3 | 97.1 |
| 256 | 20 | 87.9 | 501.7 |
| 1024 | 44 | 228.7 | 2458.9 |

**Continuous-time search**, best success probability for `t ≤ 4√N`

| graph | N | γ | success | time |
|-------|--:|--:|--------:|-----:|
| complete | 256 | 0.0039 | 1.000 | 25.2 |
| hypercube d=8 | 256 | 0.1471 | 0.755 | 27.6 |
| torus 16×16 | 256 | 0.4899 | 0.265 | 61.6 |
| torus 4⁵ | 1024 | 0.1144 | 0.812 | 55.2 |

The two-dimensional lattice performs poorly, in line with the known dimension dependence
of Childs–Goldstone search.

**Szegedy hitting time on cycles** (exponents 1.000 quantum, 2.002 classical)

| N | quantum | classical |
|--:|--------:|----------:|
| 16 | 4 | 42.5 |
| 32 | 8 | 170.5 |
| 64 | 16 | 682.5 |
| 128 | 32 | 2730.5 |

**Decoherence on C₁₀₁ after 40 steps:** position standard deviation 21.66, 19.00, 13.77
and 6.32 for `p` = 0, 0.05, 0.2 and 1.

## Limitations

- Quantum hitting time measures detection of a marked set, not the probability of
  finding it; the implementation assumes a symmetric chain.
- Costs count walk steps only. Amplitude amplification, which would improve on plain
  restarting, is not applied.
- Everything is exact classical simulation, so sizes are limited by memory.

## References

1. Y. Aharonov, L. Davidovich, N. Zagury. *Quantum random walks.* Phys. Rev. A 48, 1993.
2. A. Ambainis, E. Bach, A. Nayak, A. Vishwanath, J. Watrous. *One-dimensional quantum walks.* STOC 2001.
3. E. Farhi, S. Gutmann. *Quantum computation and decision trees.* Phys. Rev. A 58, 1998.
4. N. Shenvi, J. Kempe, K. B. Whaley. *Quantum random-walk search algorithm.* Phys. Rev. A 67, 2003.
5. A. Ambainis, J. Kempe, A. Rivosh. *Coins make quantum walks faster.* SODA 2005.
6. A. M. Childs, J. Goldstone. *Spatial search by quantum walk.* Phys. Rev. A 70, 2004.
7. M. Szegedy. *Quantum speed-up of Markov chain based algorithms.* FOCS 2004.
8. V. Kendon, B. Tregenna. *Decoherence can be useful in quantum walks.* Phys. Rev. A 67, 2003.
9. R. Portugal. *Quantum Walks and Search Algorithms.* Springer, 2nd ed., 2018.

---

**Author:** Dr. Kainat Rizwan
