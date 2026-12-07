# Matrix Product State Quantum Simulator with Truncation Control and Two-Site DMRG

## Overview

A from-scratch tensor-network simulator for qubit chains, written with NumPy only. It has two parts:

1. **MPS circuit simulation.** Quantum states are stored as matrix product states in mixed canonical form. Two-qubit gates are applied with an SVD and an optimal truncation (maximum bond dimension and/or relative singular-value cutoff). Long-range gates are routed with SWAP networks. A dense state-vector simulator serves as the exact reference.
2. **Two-site DMRG.** Ground states of nearest-neighbour Hamiltonians (XXZ chains and the transverse-field Ising model) are found variationally on an MPS/MPO pair, using a matrix-free Lanczos eigensolver for each local problem.

Modules in `mps_sim/`:

| Module | Contents |
|---|---|
| `gates.py` | Pauli, Clifford, rotation, controlled-phase, Haar-random gates |
| `statevector.py` | Dense reference simulator, entropy and Pauli expectation values |
| `mps.py` | MPS, canonicalisation, truncated two-site updates, entropies, overlaps, exact sampling, TT-SVD compression |
| `circuit.py` | Circuit container, SWAP routing, GHZ / QFT / brickwork / variational builders |
| `mpo.py` | Hamiltonian MPOs (bond dimension 5), BLAS-backed environment updates, free-fermion TFIM oracle |
| `dmrg.py` | Lanczos ground-state solver and two-site DMRG sweeps |

## How it works

**Representation.** Site tensors have shape `(chi_l, 2, chi_r)`. The state is kept with an orthogonality centre: sites to the left are left-orthonormal, sites to the right are right-orthonormal. The centre is moved with QR sweeps.

**Gate application.** To apply a gate on sites `(i, i+1)`, the centre is moved to `i`, the two tensors are merged into `theta[l,a,b,r]`, the gate is contracted, and `theta` is reshaped to a `(2 chi_l) x (2 chi_r)` matrix and factorised by SVD. Because of the canonical form the singular values are the exact Schmidt coefficients across that bond, so keeping the `chi` largest is the optimal rank-`chi` approximation and the discarded weight `eps = sum_{k>chi} s_k^2` is exact. The product `prod(1 - eps_k)` over all gates estimates the final fidelity.

**Entanglement.** Von Neumann entropy across any cut is read off the Schmidt values. Area-law states (shallow circuits, gapped ground states) need small `chi`; random deep circuits grow entropy linearly and exhaust any fixed `chi`.

**Sampling.** With the centre at site 0 the state is right-orthonormal, so basis states can be sampled exactly one site at a time from conditional probabilities in `O(n chi^2)` per shot.

**DMRG.** For each bond, the effective Hamiltonian `H_eff = L · W_i · W_{i+1} · R` acts on the two-site tensor `theta`. The lowest eigenvector is found by Lanczos with full reorthogonalisation, then an SVD splits it back, truncating to `chi_max`. Left and right environments are cached and updated incrementally while sweeping left-to-right and back.

## Complexity

With `n` qubits, bond dimension `chi`, MPO bond dimension `D`:

| Operation | Time | Space |
|---|---|---|
| Two-qubit gate (adjacent) | `O(chi^3)` | `O(n chi^2)` |
| Long-range gate at distance `d` | `O(d chi^3)` (SWAP network) | same |
| Overlap / expectation of a product operator | `O(n chi^3)` | `O(chi^2)` |
| Entropy of one cut | `O(n chi^3)` for re-canonicalising + `O(chi^3)` SVD | |
| Sampling, per shot | `O(n chi^2)` | |
| DMRG sweep (Lanczos with `k` matvecs) | `O(n k chi^3 D + n chi^3 D^2)` | `O(n chi^2 D)` |
| Dense state vector | `O(2^n)` per gate | `O(2^n)` |

## Usage

```python
import numpy as np
from mps_sim import ghz_circuit, random_brickwork, dmrg, tfim_mpo, tfim_exact_energy

# 100-qubit GHZ state with bond dimension 2
m = ghz_circuit(100).run_mps()
print(m.max_bond_dim(), m.entropy(50))

# Truncated simulation of a random circuit
c = random_brickwork(12, 12, np.random.default_rng(1))
m = c.run_mps(max_bond=16)
print(m.record.fidelity_estimate)

# Ground state of the critical transverse-field Ising chain
res = dmrg(tfim_mpo(32, j=1.0, g=1.0), chi_max=32, sweeps=8)
print(res.energy, tfim_exact_energy(32), res.mps.entropy(16))
```

Run the tests and the demo from this folder:

```
python -m pytest -q
python examples/demo.py
```

## Results

Output of `examples/demo.py` (seeded; timings are indicative):

```
== 1. GHZ state on 100 qubits (dense vector would need 2^100 amplitudes) ==
max bond dim = 2, S(50|50) = 0.693147 (ln2 = 0.693147)
200 shots: all-zeros 99, all-ones 101, other 0

== 2. Haar-random brickwork, n=12, depth 12: fidelity vs bond dimension ==
  chi  true fidelity   estimate  sum disc.
    4       0.130312   0.138889   1.90e+00
    8       0.423175   0.419451   8.43e-01
   16       0.809252   0.804709   2.13e-01
   32       0.979257   0.979227   2.09e-02
   64       1.000000   1.000000   0.00e+00

== 3. Shallow variational circuit, n=60, 4 layers (low entanglement) ==
chi_max = 16, middle entropy = 0.2670, discarded = 0.00e+00, time = 0.04s

== 4. DMRG ground states ==
critical TFIM n=16: E=-20.0163879005 exact=-20.0163879005 err=1.2e-13 S(mid)=0.4234 sweeps=2 (0.27s)
critical TFIM n=32: E=-40.3843131612 exact=-40.3843131612 err=3.8e-13 S(mid)=0.4857 sweeps=3 (1.15s)
Heisenberg n=40: E/site = -1.754147 (bulk Bethe-ansatz limit -1.772589, open-boundary offset), S(mid) = 0.7618

== 5. Entropy of TFIM ground state (n=32, chi=32) vs transverse field ==
g=0.5  S(mid) = 0.0029
g=1.0  S(mid) = 0.4857
g=2.0  S(mid) = 0.0888
```

Observations:

- GHZ on 100 qubits needs only `chi = 2`, with entropy exactly `ln 2`.
- For Haar-random brickwork (volume-law entanglement) at `n = 12` the fidelity rises from about 0.13 at `chi = 4` to 0.98 at `chi = 32`, and the product-of-`(1-eps)` estimate tracks the true fidelity closely.
- DMRG reproduces the free-fermion exact energy of the open critical Ising chain to about `1e-13`, and the mid-chain entropy grows at criticality (logarithmically with size, central charge 1/2) compared with the gapped phases.

## Tests

`pytest` covers: unitarity of the gates; exact agreement between MPS and dense simulation (including reversed and long-range gates); canonical-form invariants under centre moves; entropies versus dense SVD; monotone fidelity in `chi` and the quality of the fidelity estimate; QFT versus the DFT; expectation values and sampling statistics; TT-SVD compression; MPO versus Kronecker-product Hamiltonians; Lanczos versus `eigh`; DMRG versus exact diagonalisation (Heisenberg) and the Jordan-Wigner free-fermion energy (TFIM); and the variational bound.

## References

- S. R. White, "Density matrix formulation for quantum renormalization groups", *Phys. Rev. Lett.* 69, 2863 (1992).
- U. Schollwöck, "The density-matrix renormalization group in the age of matrix product states", *Ann. Phys.* 326, 96 (2011).
- G. Vidal, "Efficient classical simulation of slightly entangled quantum computations", *Phys. Rev. Lett.* 91, 147902 (2003).
- I. Oseledets, "Tensor-train decomposition", *SIAM J. Sci. Comput.* 33, 2295 (2011).
- Y. Zhou, E. M. Stoudenmire, X. Waintal, "What limits the simulation of quantum computers?", *Phys. Rev. X* 10, 041038 (2020).
- P. Pfeuty, "The one-dimensional Ising model with a transverse field", *Ann. Phys.* 57, 79 (1970).

---

**Author:** Dr. Kainat Rizwan
