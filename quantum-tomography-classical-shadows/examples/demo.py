"""Tour of the toolkit: reconstruction, shadows, derandomisation and process tomography."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from shadow_tomography import (
    average_gate_fidelity,
    collect_global_shadow,
    collect_pauli_shadow,
    compressed_sensing,
    depolarise,
    derandomized_settings,
    estimate_from_settings,
    expectation,
    fidelity,
    ghz_state,
    linear_inversion,
    mle_accelerated,
    mle_iterative,
    optimise_bias,
    pauli_expectations,
    pauli_matrix,
    process_tomography,
    project_to_density,
    simulate_tomography,
)
from shadow_tomography.process import amplitude_damping
from shadow_tomography.states import projector


def reconstruction() -> None:
    print("== Full tomography of a noisy 3-qubit GHZ state (27 settings) ==")
    truth = depolarise(projector(ghz_state(3)), 0.05)
    print(f"{'shots':>6} {'method':<20} {'fidelity':>9} {'min eig':>9} {'iters':>6} {'sec':>6}")
    for shots in (100, 1000):
        data = simulate_tomography(truth, shots, np.random.default_rng(0))
        for name, solver in (
            ("linear inversion", None),
            ("projected inversion", None),
            ("MLE (R rho R)", mle_iterative),
            ("MLE (accelerated)", mle_accelerated),
        ):
            start = time.perf_counter()
            iters = "-"
            if solver:
                result = solver(data, tol=1e-4)
                rho, iters = result.rho, result.iterations
            else:
                rho = linear_inversion(data)
                if name.startswith("projected"):
                    rho = project_to_density(rho)
            elapsed = time.perf_counter() - start
            low = np.linalg.eigvalsh(rho)[0]
            f = f"{fidelity(rho, truth):9.4f}" if low > -1e-9 else f"{'n/a':>9}"
            low = 0.0 if abs(low) < 1e-9 else low
            print(f"{shots:>6} {name:<20} {f} {low:9.4f} {iters:>6} {elapsed:6.2f}")


def low_rank() -> None:
    print("\n== Compressed sensing: 4-qubit GHZ from a subset of 256 Paulis ==")
    truth = projector(ghz_state(4))
    exact = pauli_expectations(simulate_tomography(truth, 1))
    labels = list(exact)
    for m in (48, 96, 160):
        rng = np.random.default_rng(1)
        subset = {labels[i]: exact[labels[i]] for i in rng.choice(256, m, replace=False)}
        rho = compressed_sensing(subset, tau=1e-4, max_iter=1500)
        print(f"  {m:3d} Paulis: fidelity {fidelity(rho, truth):.4f}")


def shadows() -> None:
    print("\n== Classical shadows on 5-qubit GHZ, 4000 snapshots ==")
    psi = ghz_state(5)
    rho = projector(psi)
    rng = np.random.default_rng(2)
    local = collect_pauli_shadow(rho, 4000, rng)
    for label in ("ZZIII", "ZIIIZ", "XXXXX"):
        exact = expectation(rho, pauli_matrix(label))
        print(f"  <{label}>  exact {exact:+.3f}  estimate {local.estimate_pauli(label, 8):+.3f}")
    print(f"  Renyi-2 entropy of qubits 0,1: {local.renyi_entropy([0, 1]):.3f} (exact 1.000)")
    wide = collect_global_shadow(rho, 4000, rng)
    print(f"  GHZ fidelity, global rotations: {wide.estimate(rho, 8):.3f}")
    print(f"  GHZ fidelity, local Paulis:     {expectation(local.reconstruct(), rho):.3f}")


def measurement_design() -> None:
    print("\n== Measurement design for a 6-qubit Ising energy, 600 shots, 40 trials ==")
    n = 6
    terms = {}
    for q in range(n - 1):
        terms["I" * q + "ZZ" + "I" * (n - q - 2)] = -1.0
    for q in range(n):
        terms["I" * q + "X" + "I" * (n - q - 1)] = -0.3
    psi = ghz_state(n)
    rho = projector(psi)
    exact = sum(c * expectation(rho, pauli_matrix(p)) for p, c in terms.items())
    labels, coeffs = list(terms), np.array(list(terms.values()))
    bias = optimise_bias(terms)
    settings = derandomized_settings(labels, 600)
    errors = {"uniform shadows": [], "locally biased": [], "derandomised": []}
    for trial in range(40):
        rng = np.random.default_rng(100 + trial)
        for name, b in (("uniform shadows", None), ("locally biased", bias)):
            shadow = collect_pauli_shadow(rho, 600, rng, b)
            errors[name].append(shadow.estimate_hamiltonian(terms) - exact)
        values = estimate_from_settings(rho, settings, labels, rng)
        errors["derandomised"].append(float(coeffs @ values) - exact)
    print(f"  exact energy {exact:.3f}")
    for name, err in errors.items():
        print(f"  {name:<16} RMSE {np.sqrt(np.mean(np.square(err))):.3f}")


def process() -> None:
    print("\n== Process tomography of amplitude damping (gamma = 0.1) ==")
    kraus = amplitude_damping(0.1)
    exact = average_gate_fidelity(process_tomography(kraus, 1), np.eye(2))
    print(f"  exact average gate fidelity to identity: {exact:.4f}")
    for shots in (100, 10000):
        choi = process_tomography(kraus, shots, np.random.default_rng(3))
        print(f"  {shots:>5} shots/setting: {average_gate_fidelity(choi, np.eye(2)):.4f}")


if __name__ == "__main__":
    begin = time.perf_counter()
    reconstruction()
    low_rank()
    shadows()
    measurement_design()
    process()
    print(f"\nTotal time {time.perf_counter() - begin:.1f} s")
