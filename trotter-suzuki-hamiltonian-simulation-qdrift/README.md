# Hamiltonian Simulation: Trotter-Suzuki Product Formulas and qDRIFT

## Overview

Simulating `exp(-iHt)` for a Hamiltonian written as a sum of Pauli strings is the core subroutine of quantum simulation. This project implements the standard compilers from scratch with numpy only:

- **Pauli algebra** in symplectic form, applying any Pauli string or rotation to a state vector in `O(2^n)` without building matrices.
- **Product formulas**: Lie-Trotter (order 1), Strang (order 2) and Suzuki's fractal recursion (orders 4, 6, ...), expressed as explicit gate schedules with several term orderings (given, magnitude, commuting-grouped, random).
- **qDRIFT**: the randomised compiler whose cost depends only on the 1-norm `lambda`, with an exact averaged-channel computation for small systems.
- **Analysis**: spectral-norm error, empirical order fits, the commutator error bound for first order, and searches for the cheapest step count reaching a target accuracy.
- **References**: dense diagonalisation and a matrix-free Taylor series.

## How it works

Write `H = sum_j h_j P_j`. A step of Lie-Trotter is `prod_j exp(-i h_j P_j dt)`, with error `O(dt^2)` per step governed by commutators of non-commuting terms. The Strang formula `S2(t)` is the symmetric product of half-steps, with error `O(t^3/r^2)` overall. Suzuki's recursion

`S_{2k}(t) = S_{2k-2}(p_k t)^2 S_{2k-2}((1-4p_k) t) S_{2k-2}(p_k t)^2`, `p_k = 1/(4 - 4^{1/(2k-1)})`

raises the order by two at the price of five sub-steps (one with negative time). For Pauli sums the first-order error satisfies
`||e^{-iHt} - S1(t/r)^r|| <= (t^2 / 2r) sum_{j<k} ||[H_j, H_k]||`, and since two Pauli strings either commute or anticommute each commutator norm is exactly `2|h_j h_k|` or `0`.

qDRIFT samples term `j` with probability `|h_j|/lambda` and applies `exp(-i sign(h_j) P_j lambda t/N)`; the averaged channel is within `2 lambda^2 t^2 / N` of exact in diamond norm, independent of term count or locality.

## Complexity

| Quantity | Cost |
|---|---|
| One Pauli rotation on `n` qubits | `O(2^n)` time, `O(2^n)` memory |
| Order `2k` step | `O(5^{k-1} m)` rotations (`m` terms) |
| `r` steps at order `p` to reach error `eps` | `r = O((t^{p+1}/eps)^{1/p})` |
| qDRIFT | `N = O(lambda^2 t^2 / eps)` rotations |
| Dense reference (eigh) | `O(8^n)` time, `O(4^n)` memory |

## Usage

```python
from hamiltonian_sim import *

h = transverse_field_ising(5, j=1.0, h=1.0)
u = trotter_unitary(h, t=1.0, steps=8, order=4)
print(operator_error(u, exact_unitary(h, 1.0)))

psi = product_state(10)
out = evolve(transverse_field_ising(10, 1.0, 0.7), psi, t=2.0, steps=20, order=2)
```

Run `python examples/demo.py` for the benchmarks and `python -m pytest -q` for the tests.

## Results

Output of the demo (5-qubit open TFIM, `J=h=1`, `t=1`, operator-norm error):

| Steps | Order 1 | Order 2 | Order 4 | Order-1 bound |
|---:|---:|---:|---:|---:|
| 2 | 1.008e+00 | 4.266e-01 | 1.064e-02 | 4.0 |
| 8 | 2.228e-01 | 2.391e-02 | 4.326e-05 | 1.0 |
| 32 | 5.486e-02 | 1.484e-03 | 1.705e-07 | 0.25 |

Fitted convergence orders: 1.05, 2.04, 3.98.

Cost to reach error `1e-3`:

| Method | Steps | Rotations |
|---|---:|---:|
| Order 1 | 1750 | 15750 |
| Order 2 | 39 | 663 |
| Order 4 | 4 | 324 |
| Order 6 | 2 | 802 |
| qDRIFT (guarantee) | - | 162000 |

qDRIFT's averaged-channel error on a 3-qubit chain falls as `1/N`: 0.654 (N=10), 0.227 (N=40), 0.0624 (N=160). With N=40 samples a single circuit has trace distance 0.309 from the exact state, while the averaged ensemble reaches 0.111.

A 10-qubit quench from the all-up state (order 2, 20 steps) matches the Taylor reference for `<Z_0>` to about `5e-4` at `t=2`.

## References

- H. F. Trotter, "On the product of semi-groups of operators", Proc. AMS 10 (1959).
- M. Suzuki, "Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations", Phys. Lett. A 146 (1990).
- S. Lloyd, "Universal quantum simulators", Science 273 (1996).
- A. M. Childs, Y. Su, M. C. Tran, N. Wiebe, S. Zhu, "Theory of Trotter error with commutator scaling", Phys. Rev. X 11 (2021).
- E. Campbell, "Random compiler for fast Hamiltonian simulation", Phys. Rev. Lett. 123 (2019).
- A. M. Childs, A. Ostrander, Y. Su, "Faster quantum simulation by randomization", Quantum 3 (2019).

---

**Author:** Dr. Kainat Rizwan
