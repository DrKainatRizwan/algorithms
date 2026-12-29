# Quantum State and Process Tomography with Classical Shadows

## Overview

How do you learn what a quantum device actually prepared? This project implements the two answers in common use, from scratch in NumPy, against a simulated device:

* **Reconstruct everything.** Linear inversion, maximum likelihood, compressed sensing and process tomography return a full density or Choi matrix. Their cost grows exponentially with the number of qubits.
* **Predict only what you need.** Classical shadows estimate many local observables, fidelities and subsystem entropies from one modest set of randomised measurements.

| Module | Contents |
|--------|----------|
| `states.py` | Pauli operators, GHZ/W/random states, fidelity, trace distance, partial trace |
| `measurements.py` | Pauli-basis measurement simulation and outcome counts |
| `estimators.py` | Linear inversion, PSD projection, two MLE solvers, compressed sensing, bootstrap |
| `shadows.py` | Pauli and global shadows, median of means, purity and Rényi-2 entropy, locally biased sampling |
| `derandomize.py` | Greedy derandomised selection of measurement bases |
| `process.py` | Choi matrices, process tomography, CPTP projection, average gate fidelity |

Qubit 0 is the most significant bit, so `"XZ"` measures X on qubit 0 and Z on qubit 1.

## How it works

**Linear inversion** uses `ρ = 2⁻ⁿ Σ_P ⟨P⟩ P`, pooling every measurement setting that agrees with `P` on its support. With finite data the result usually has negative eigenvalues. Projecting the spectrum onto the probability simplex gives the nearest physical state in Frobenius norm.

**Maximum likelihood** maximises `Σ f_k log p_k(ρ)` over density matrices.
* The `RρR` iteration multiplies the state by `R(ρ) = Σ (f_k/p_k) E_k` on both sides. It dilutes the step towards the identity whenever the likelihood would drop.
* The accelerated solver takes momentum steps followed by projection onto the density matrices, with backtracking and restarts.
* Both stop when `λ_max(R) − 1 < tol`, which by concavity bounds the remaining log-likelihood gap.

**Compressed sensing** recovers low-rank states from a random subset of Pauli expectations by nuclear-norm-regularised least squares over the PSD cone, solved with FISTA.

**Classical shadows.** Each copy is measured in a random basis. Inverting the measurement channel gives an unbiased snapshot: `⊗(3U†|b⟩⟨b|U − I)` for local Paulis, or `(2ⁿ+1)U†|b⟩⟨b|U − I` for global rotations.
* A weight-`k` Pauli is estimated with variance at most `3^k`, independent of the number of qubits.
* Purity is a U-statistic over pairs of snapshots.
* Global rotations are drawn from the Haar measure. It is a 3-design, like the Clifford group, so the estimator and its variance bound carry over.

**Measurement design.** *Locally biased* shadows optimise the basis distribution of each qubit for a given Hamiltonian by block-coordinate descent on the diagonal variance term. *Derandomisation* fixes bases one qubit at a time so that the expected confidence bound `Σ_o exp(−ε²h_o/2)` never increases, where `h_o` counts the measurements of observable `o`.

**Process tomography** sends all `6ⁿ` products of Pauli eigenstates through the channel, fits the Choi matrix by least squares and projects it onto completely positive, trace-preserving maps with Dykstra's algorithm.

## Complexity

Here `n` is the number of qubits, `d = 2ⁿ`, `M` the number of snapshots, `K = 6ⁿ` the number of (setting, outcome) pairs and `L` the number of observables.

| Task | Time | Memory |
|------|------|--------|
| Linear inversion | O(4ⁿ (3ⁿ + d²)) worst case | O(d² + 6ⁿ) |
| MLE, per iteration | O(K d² + d³) | O(K d) |
| Compressed sensing with `m` Paulis, per iteration | O(m d² + d³) | O(m d²) |
| Pauli-shadow estimate of one observable | O(M n) | O(M n) |
| Purity of a `k`-qubit subsystem | O(M² k) | O(M²) |
| Global shadow collection / estimate | O(M d³) / O(M d²) | O(M d) |
| Derandomisation of `S` settings | O(S n L) | O(L n) |
| Process tomography | design matrix `18ⁿ × 16ⁿ`, practical for n ≤ 2 | O(18ⁿ 16ⁿ) |

## Usage

```python
import numpy as np
from shadow_tomography import (
    collect_pauli_shadow, fidelity, ghz_state, mle_accelerated, simulate_tomography,
)
from shadow_tomography.states import projector

rng = np.random.default_rng(0)
rho = projector(ghz_state(3))

data = simulate_tomography(rho, shots_per_setting=500, rng=rng)
print(fidelity(mle_accelerated(data).rho, rho))

shadow = collect_pauli_shadow(rho, 5000, rng)
print(shadow.estimate_pauli("ZZI", groups=5), shadow.renyi_entropy([0]))
```

Run the tests and the demonstration with:

```bash
python -m pytest -q
python examples/demo.py
```

## Results

All numbers come from `examples/demo.py` (seeded, about 8 s in total).

**3-qubit GHZ state with 5 % depolarising noise, all 27 Pauli settings**

| Shots per setting | Method | Fidelity | Smallest eigenvalue | Iterations |
|---:|---|---:|---:|---:|
| 100 | linear inversion | n/a (unphysical) | −0.096 | – |
| 100 | projected inversion | 0.915 | 0 | – |
| 100 | MLE, RρR | 0.952 | 0 | 268 |
| 100 | MLE, accelerated | 0.947 | 0 | 37 |
| 1000 | linear inversion | n/a (unphysical) | −0.025 | – |
| 1000 | projected inversion | 0.961 | 0 | – |
| 1000 | MLE, RρR | 0.977 | 0 | 286 |
| 1000 | MLE, accelerated | 0.974 | 0 | 44 |

**Compressed sensing, 4-qubit GHZ, exact expectations:** 48 of 256 Paulis give fidelity 0.500 (recovery fails), while 96 or 160 give 1.000.

**Shadows, 5-qubit GHZ, 4000 snapshots:** the three tested correlators are within 0.03 of their exact value of 1. The Rényi-2 entropy of two qubits is 0.961 (exact 1). The GHZ fidelity estimate is 0.992 with global rotations.

**6-qubit Ising energy, 600 shots, RMSE over 40 trials** (the state is GHZ, exact energy −5)

| Strategy | RMSE |
|---|---:|
| uniform Pauli shadows | 0.276 |
| locally biased shadows | 0.093 |
| derandomised settings | 0.034 |

The advantage of the last two depends on the Hamiltonian and state. Here the large terms all share the Z basis.

**Amplitude damping, γ = 0.1:** the average gate fidelity to the identity is 0.966 from exact data, 0.950 with 100 shots per setting and 0.966 with 10 000.

## Limitations

* Measurements are simulated with ideal readout; state-preparation and measurement errors are not modelled.
* Dense matrices restrict full reconstruction to a handful of qubits.
* Estimates from shadows are unbiased and can fall slightly outside the physical range, for example a correlator of 1.017.

## References

1. Z. Hradil, "Quantum-state estimation", *Phys. Rev. A* 55, R1561 (1997).
2. J. Řeháček, Z. Hradil, E. Knill, A. I. Lvovsky, "Diluted maximum-likelihood algorithm for quantum tomography", *Phys. Rev. A* 75, 042108 (2007).
3. J. A. Smolin, J. M. Gambetta, G. Smith, "Efficient method for computing the maximum-likelihood quantum state from measurements with additive Gaussian noise", *Phys. Rev. Lett.* 108, 070502 (2012).
4. J. Shang, Z. Zhang, H. K. Ng, "Superfast maximum-likelihood reconstruction for quantum tomography", *Phys. Rev. A* 95, 062336 (2017).
5. D. Gross, Y.-K. Liu, S. T. Flammia, S. Becker, J. Eisert, "Quantum state tomography via compressed sensing", *Phys. Rev. Lett.* 105, 150401 (2010).
6. H.-Y. Huang, R. Kueng, J. Preskill, "Predicting many properties of a quantum system from very few measurements", *Nature Physics* 16, 1050 (2020).
7. H.-Y. Huang, R. Kueng, J. Preskill, "Efficient estimation of Pauli observables by derandomization", *Phys. Rev. Lett.* 127, 030503 (2021).
8. C. Hadfield, S. Bravyi, R. Raymond, A. Mezzacapo, "Measurements of quantum Hamiltonians with locally-biased classical shadows", *Commun. Math. Phys.* 391, 951 (2022).
9. F. Mezzadri, "How to generate random matrices from the classical compact groups", *Notices of the AMS* 54, 592 (2007).
10. M. A. Nielsen, I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press.

---

**Author:** Dr. Kainat Rizwan
