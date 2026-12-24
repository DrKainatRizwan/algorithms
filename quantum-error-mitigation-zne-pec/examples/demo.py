"""Compare error-mitigation methods on a Trotterised Ising chain."""
from __future__ import annotations

import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from error_mitigation import (  # noqa: E402
    Circuit, NoiseModel, Observable, ProbabilisticErrorCanceller, ReadoutModel,
    bayesian_unfold, calibrate, clifford_data_regression, expectation,
    exponential_fit, ideal_expectation, invert, parity_operator, polynomial_fit,
    project_to_simplex, richardson_weights, sampled_expectation, simulate,
    symmetry_verify, tfim_circuit, virtual_distillation, zero_noise_extrapolate,
)

NOISE = NoiseModel(p1=0.002, p2=0.012)
OBS = Observable.average(4, "X")


def noisy(circuit: Circuit, noise: NoiseModel = NOISE) -> float:
    return expectation(simulate(circuit, noise), OBS)


def report(label: str, value: float, ideal: float) -> None:
    print(f"  {label:<34s} {value:+.5f}   error {abs(value - ideal):.5f}")


def compare_methods(circuit: Circuit, noise: NoiseModel) -> None:
    ideal = ideal_expectation(circuit, OBS)
    run = partial(noisy, noise=noise)
    rho = simulate(circuit, noise)
    print(f"  {'ideal':<34s} {ideal:+.5f}")
    report("unmitigated", expectation(rho, OBS), ideal)
    for label, fit in (
        ("ZNE linear", partial(polynomial_fit, degree=1)),
        ("ZNE Richardson", None),
        ("ZNE exponential (asymptote 0)", partial(exponential_fit, asymptote=0.0)),
    ):
        kwargs = {} if fit is None else {"extrapolator": fit}
        report(label, zero_noise_extrapolate(circuit, run, **kwargs).value, ideal)
    canceller = ProbabilisticErrorCanceller(NOISE)
    report("PEC (infinite samples)", canceller.exact(circuit, noise, OBS), ideal)
    report("Clifford data regression", clifford_data_regression(circuit, OBS, run, seed=1).value, ideal)
    report("virtual distillation M=2", virtual_distillation(rho, OBS, 2), ideal)
    verified, acceptance = symmetry_verify(rho, parity_operator(4))
    report(f"parity check (accept {acceptance:.3f})", expectation(verified, OBS), ideal)


def sampling_cost(circuit: Circuit) -> None:
    """RMS error at a comparable measurement budget, over 20 repetitions."""
    ideal = ideal_expectation(circuit, OBS)
    budget, repeats = 6000, 20
    rng = np.random.default_rng(0)
    raw, zne = [], []
    states: dict[int, np.ndarray] = {}

    def sampled(folded: Circuit, shots: int) -> float:
        key = len(folded)
        if key not in states:
            states[key] = simulate(folded, NOISE)
        return sampled_expectation(states[key], OBS, shots, rng)

    for _ in range(repeats):
        raw.append(sampled(circuit, budget))
        zne.append(zero_noise_extrapolate(circuit, partial(sampled, shots=budget // 3)).value)
    canceller = ProbabilisticErrorCanceller(NOISE)
    pec = [canceller.estimate(circuit, NOISE, OBS, budget, seed=s, single_shot=True).value
           for s in range(repeats)]
    for label, values in (("unmitigated", raw), ("ZNE Richardson", zne), ("PEC", pec)):
        rms = float(np.sqrt(np.mean((np.array(values) - ideal) ** 2)))
        print(f"  {label:<18s} RMS error {rms:.4f}  ({len(values)} runs)")
    weights = richardson_weights((1.0, 3.0, 5.0))
    print(f"  Richardson weight one-norm {np.abs(weights).sum():.3f}, "
          f"PEC gamma {canceller.gamma(circuit):.3f}")


def readout_demo() -> None:
    rng = np.random.default_rng(3)
    device = ReadoutModel((0.02, 0.03, 0.02, 0.04), (0.06, 0.05, 0.08, 0.05))
    fitted = calibrate(device, 20_000, rng)
    truth = np.zeros(16)
    truth[[0, 15]] = 0.5
    measured = device.sample(truth, 8192, rng)
    for label, estimate in (
        ("raw counts", measured),
        ("matrix inversion", invert(fitted, measured)),
        ("inversion + simplex projection", project_to_simplex(invert(fitted, measured))),
        ("iterative Bayesian unfolding", bayesian_unfold(fitted, measured)),
    ):
        tv = 0.5 * np.abs(estimate - truth).sum()
        print(f"  {label:<34s} TV distance {tv:.4f}   min entry {estimate.min():+.4f}")


def main() -> None:
    start = time.perf_counter()
    circuit = tfim_circuit(4, 4)
    print(f"TFIM, 4 qubits, 4 Trotter steps, {len(circuit)} gates, observable <X>/site")
    print("\n[1] Depolarising noise (p1=0.002, p2=0.012)")
    compare_methods(circuit, NOISE)
    print("\n[2] Same, plus amplitude damping 0.004 that PEC does not model")
    compare_methods(circuit, NoiseModel(NOISE.p1, NOISE.p2, damping=0.004))
    print("\n[3] Finite sampling, 6000 shots per Pauli term")
    sampling_cost(circuit)
    print("\n[4] Readout mitigation on a GHZ distribution, 8192 shots")
    readout_demo()
    print("\n[5] PEC overhead against circuit depth")
    canceller = ProbabilisticErrorCanceller(NOISE)
    for steps in (2, 4, 8, 16, 32):
        gamma = canceller.gamma(tfim_circuit(4, steps))
        print(f"  steps {steps:>2d}: gamma {gamma:8.2f}   sample factor gamma^2 {gamma**2:11.1f}")
    print(f"\nfinished in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
