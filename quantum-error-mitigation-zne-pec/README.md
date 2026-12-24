# Quantum Error Mitigation: ZNE, PEC, Readout Correction and Data-Driven Methods

## Overview

Near-term quantum processors cannot yet run full error correction, but many
expectation values can still be repaired by classical post-processing. This
project implements the main error-mitigation techniques from scratch, on top
of an exact density-matrix simulator with gate, damping and readout noise, so
that every method can be compared with the true noiseless answer.

```
error_mitigation/
  circuits.py    gates, circuits, Pauli observables, Ising and random circuits
  simulator.py   Kraus noise, superoperator simulation, shot sampling
  zne.py         unitary folding, Richardson / polynomial / exponential fits
  pec.py         quasi-probability inversion of Pauli noise, Monte Carlo
  readout.py     calibration, inversion, simplex projection, Bayesian unfolding
  learning.py    Clifford data regression, virtual distillation, parity checks
```

## How it works

**Zero-noise extrapolation (ZNE).** Replacing a gate `G` by `G G† G` leaves the
ideal circuit unchanged but roughly triples its noise. The observable is
measured at several scale factors and extrapolated to zero. Richardson
extrapolation uses Lagrange weights `w_i = prod_k x_k / (x_k - x_i)`; their
one-norm measures how much shot noise is amplified.

**Probabilistic error cancellation (PEC).** A Pauli channel is diagonal in the
Pauli basis, so its inverse is a signed mixture of Pauli gates. Sampling from
the normalised absolute weights and multiplying outcomes by `gamma * sign`
gives an unbiased estimator. For depolarising noise on `k` qubits
`gamma = (1 + (1 - 2/4^k) p) / (1 - p)` per gate, and the circuit overhead is
the product over gates.

**Readout correction.** Independent per-qubit assignment matrices are
calibrated from the all-zeros and all-ones states, then removed by inversion,
inversion with projection onto the simplex, or iterative Bayesian unfolding.

**Clifford data regression (CDR).** Most rotations are snapped to Clifford
angles to give classically simulable training circuits. A linear map from
noisy to ideal values is fitted and applied to the target circuit. Labels come
from a state-vector simulator here, standing in for a stabiliser simulator.

**Virtual distillation and symmetry verification.** `Tr(rho^M O) / Tr(rho^M)`
suppresses the incoherent part of the state. The Ising circuits conserve the
parity `X...X`, so weight outside the even sector can be projected away.
Both are evaluated exactly from the density matrix, not from a measurement
protocol.

## Complexity

With `n` qubits, `G` gates and `k <= 2` qubits per gate:

| Operation | Time | Space |
|-----------|------|-------|
| State-vector simulation | O(G · 2^n · 2^k) | O(2^n) |
| Density-matrix simulation | O(G · 4^n · 4^k) | O(4^n) |
| ZNE with scales `s_i` | sum of s_i simulations | O(4^n) |
| PEC with `N` samples, `U` distinct circuits | O(U · G · 4^n · 4^k + N·G) | O(4^n + N·G) |
| Tensored readout inversion | O(n · 2^n) | O(2^n) |
| Bayesian unfolding, `T` iterations | O(T · n · 2^n) | O(2^n) |
| CDR with `m` training circuits | m noisy + m ideal simulations | O(4^n + m) |
| Virtual distillation | O(8^n log M) | O(4^n) |

PEC needs about `gamma^2` times more samples than an unmitigated estimate, and
`gamma` grows exponentially with the number of noisy gates.

## Usage

```python
from error_mitigation import (NoiseModel, Observable, expectation, simulate,
                              tfim_circuit, zero_noise_extrapolate)

circuit = tfim_circuit(n_qubits=4, steps=4)
observable = Observable.average(4, "X")
noise = NoiseModel(p1=0.002, p2=0.012)

result = zero_noise_extrapolate(
    circuit, lambda c: expectation(simulate(c, noise), observable))
print(result.noisy_values, result.value)
```

Run the tests with `python -m pytest -q` and the demo with
`python examples/demo.py` (Python 3.12 and NumPy).

## Results

Transverse-field Ising chain, 4 qubits, 4 Trotter steps, 32 gates, mean `<X>`.
The ideal value is 0.37250. Noise is depolarising with `p1 = 0.002` and
`p2 = 0.012`; the second column adds amplitude damping of 0.004, which PEC is
not told about. Entries are absolute errors.

| Method | Depolarising | With unmodelled damping |
|--------|-------------:|------------------------:|
| Unmitigated | 0.03281 | 0.04358 |
| ZNE, linear | 0.00916 | 0.01733 |
| ZNE, Richardson (1, 3, 5) | 0.00084 | 0.00281 |
| ZNE, exponential | 0.00158 | 0.00656 |
| PEC, infinite samples | 0.00000 | 0.01212 |
| Clifford data regression | 0.01112 | 0.02038 |
| Virtual distillation, M = 2 | 0.00241 | 0.00625 |
| Parity verification | 0.01640 | 0.02039 |

Finite sampling at 6000 shots per Pauli term, RMS error over 20 runs:
unmitigated 0.0354, Richardson ZNE 0.0263 (shots split over three scales),
PEC 0.0100. Richardson extrapolation is very accurate with exact expectation
values, but much of that advantage is lost to variance at this budget.

Readout correction of a GHZ distribution (8192 shots), total variation
distance: raw 0.1615, inversion 0.0066, inversion plus projection 0.0037,
Bayesian unfolding (50 iterations) 0.0065.

PEC overhead against depth:

| Trotter steps | 2 | 4 | 8 | 16 | 32 |
|---------------|---|---|---|----|----|
| gamma | 1.19 | 1.39 | 1.91 | 3.61 | 12.91 |
| gamma² | 1.4 | 1.9 | 3.7 | 13.1 | 166.6 |

These figures describe one small circuit family and noise model; they are not
a general ranking of the methods.

## Limitations

- Basis-change rotations and calibration state preparation are noiseless.
- PEC assumes the Pauli noise rates are known; learning them (for example by
  cycle benchmarking) is not implemented.
- Dense simulation limits practical sizes to about 8 qubits.

## References

- K. Temme, S. Bravyi, J. M. Gambetta, "Error mitigation for short-depth
  quantum circuits", *Physical Review Letters* 119, 180509 (2017).
- Y. Li, S. C. Benjamin, "Efficient variational quantum simulator
  incorporating active error minimisation", *Physical Review X* 7, 021050 (2017).
- S. Endo, S. C. Benjamin, Y. Li, "Practical quantum error mitigation for
  near-future applications", *Physical Review X* 8, 031027 (2018).
- T. Giurgica-Tiron et al., "Digital zero noise extrapolation for quantum
  error mitigation", *IEEE QCE* (2020).
- P. Czarnik, A. Arrasmith, P. J. Coles, L. Cincio, "Error mitigation with
  Clifford quantum-circuit data", *Quantum* 5, 592 (2021).
- W. J. Huggins et al., "Virtual distillation for quantum error mitigation",
  *Physical Review X* 11, 041036 (2021).
- X. Bonet-Monroig, R. Sagastizabal, M. Singh, T. E. O'Brien, "Low-cost error
  mitigation by symmetry verification", *Physical Review A* 98, 062339 (2018).
- G. D'Agostini, "A multidimensional unfolding method based on Bayes'
  theorem", *Nuclear Instruments and Methods A* 362, 487 (1995).

---

**Author:** Dr. Kainat Rizwan
