"""Full state reconstruction: inversion, maximum likelihood and compressed sensing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .measurements import TomographyData, outcome_bits
from .states import all_pauli_labels, fidelity, pauli_matrix


def project_simplex(values: np.ndarray) -> np.ndarray:
    """Euclidean projection of a real vector onto the probability simplex."""
    u = np.sort(values)[::-1]
    css = np.cumsum(u) - 1
    k = np.nonzero(u - css / np.arange(1, len(u) + 1) > 0)[0][-1]
    return np.clip(values - css[k] / (k + 1), 0, None)


def project_to_density(a: np.ndarray) -> np.ndarray:
    """Closest density matrix in Frobenius norm (Smolin, Gambetta, Smith 2012)."""
    w, v = np.linalg.eigh((a + a.conj().T) / 2)
    return (v * project_simplex(w)) @ v.conj().T


def pauli_expectations(data: TomographyData) -> dict[str, float]:
    """Estimate every Pauli expectation, pooling all compatible settings."""
    n = data.n_qubits
    bits = outcome_bits(np.arange(1 << n), n)
    out: dict[str, float] = {}
    for label in all_pauli_labels(n):
        support = [q for q, c in enumerate(label) if c != "I"]
        if not support:
            out[label] = 1.0
            continue
        sign = 1 - 2 * (bits[:, support].sum(axis=1) % 2)
        rows = [
            i for i, s in enumerate(data.settings)
            if all(s[q] == label[q] for q in support)
        ]
        if not rows:
            raise ValueError(f"no setting measures {label}")
        pooled = data.counts[rows].sum(axis=0)
        out[label] = float(sign @ pooled / pooled.sum())
    return out


def linear_inversion(data: TomographyData) -> np.ndarray:
    """``rho = 2^-n sum_P <P> P``; Hermitian with unit trace, possibly not PSD."""
    dim = 1 << data.n_qubits
    rho = np.zeros((dim, dim), dtype=complex)
    for label, value in pauli_expectations(data).items():
        rho += value * pauli_matrix(label)
    return rho / dim


@dataclass
class MLEResult:
    """Outcome of a likelihood maximisation."""

    rho: np.ndarray
    iterations: int
    converged: bool
    history: list[float]


def _probabilities(vectors: np.ndarray, rho: np.ndarray) -> np.ndarray:
    return np.real(np.einsum("ki,ki->k", vectors.conj() @ rho, vectors, optimize=True))


def _weights(data: TomographyData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Effects with non-zero counts, their weights and their scaling."""
    vectors = data.effect_vectors()
    freq = data.counts.ravel() / data.total_shots
    share = np.repeat(data.counts.sum(axis=1) / data.total_shots, data.counts.shape[1])
    mask = freq > 0
    return vectors[mask], freq[mask], share[mask]


def _log_likelihood(freq: np.ndarray, probs: np.ndarray) -> float:
    if np.any(probs <= 0):
        return -np.inf
    return float(freq @ np.log(probs))


def mle_iterative(
    data: TomographyData, max_iter: int = 2000, tol: float = 1e-5
) -> MLEResult:
    """The ``R rho R`` algorithm with dilution as a safeguard (Rehacek et al. 2007).

    Stops once ``lambda_max(R) - 1 < tol``. By concavity this quantity bounds
    the gap to the maximal per-shot log-likelihood.
    """
    vectors, freq, share = _weights(data)
    dim = 1 << data.n_qubits
    identity = np.eye(dim)
    rho = identity.astype(complex) / dim
    probs = share * _probabilities(vectors, rho)
    history = [_log_likelihood(freq, probs)]
    for it in range(1, max_iter + 1):
        # p_k includes the setting share, so R averages to the identity.
        r = (vectors.T * (freq * share / probs)) @ vectors.conj()
        if np.linalg.eigvalsh(r)[-1] - 1 < tol:
            return MLEResult(rho, it - 1, True, history)
        step = r
        epsilon = 1.0
        while True:
            candidate = step @ rho @ step.conj().T
            candidate /= np.trace(candidate).real
            new_probs = share * _probabilities(vectors, candidate)
            value = _log_likelihood(freq, new_probs)
            if value >= history[-1] or epsilon < 1e-6:
                break
            step = identity + epsilon * r
            epsilon /= 2
        rho, probs = (candidate + candidate.conj().T) / 2, new_probs
        history.append(value)
    return MLEResult(rho, max_iter, False, history)


def mle_accelerated(
    data: TomographyData, max_iter: int = 2000, tol: float = 1e-5
) -> MLEResult:
    """Accelerated projected gradient ascent with restarts (Shang et al. 2017)."""
    vectors, freq, share = _weights(data)
    dim = 1 << data.n_qubits
    rho = np.eye(dim, dtype=complex) / dim
    momentum = rho.copy()
    theta, step = 1.0, 1.0
    value = _log_likelihood(freq, share * _probabilities(vectors, rho))
    history = [value]

    def gradient(state: np.ndarray) -> tuple[np.ndarray, float]:
        probs = share * _probabilities(vectors, state)
        if np.any(probs <= 0):
            return np.empty(0), -np.inf
        g = (vectors.T * (freq * share / probs)) @ vectors.conj()
        return g, _log_likelihood(freq, probs)

    for it in range(1, max_iter + 1):
        g_rho, _ = gradient(rho)
        if np.linalg.eigvalsh(g_rho)[-1] - 1 < tol:
            return MLEResult(rho, it - 1, True, history)
        g, base = gradient(momentum)
        if not np.isfinite(base):
            momentum, theta = rho.copy(), 1.0
            g, base = gradient(momentum)
        step *= 1.5
        while True:
            candidate = project_to_density(momentum + step * g)
            diff = candidate - momentum
            new_value = _log_likelihood(freq, share * _probabilities(vectors, candidate))
            linear = np.real(np.vdot(g, diff))
            quadratic = np.linalg.norm(diff) ** 2 / (2 * step)
            if new_value >= base + linear - quadratic - 1e-15 or step < 1e-10:
                break
            step *= 0.5
        if new_value < value:
            momentum, theta = rho.copy(), 1.0  # restart, keep the monotone iterate
        else:
            theta_next = (1 + np.sqrt(1 + 4 * theta**2)) / 2
            momentum = candidate + (theta - 1) / theta_next * (candidate - rho)
            rho, theta, value = candidate, theta_next, new_value
        history.append(value)
    return MLEResult(rho, max_iter, False, history)


def compressed_sensing(
    expectations: dict[str, float], tau: float = 0.01, max_iter: int = 500
) -> np.ndarray:
    """Low-rank recovery from a subset of Pauli expectations (Gross et al. 2010).

    Solves ``min 1/2 sum_P (tr(P rho)/sqrt(d) - y_P/sqrt(d))^2 + tau tr(rho)``
    over ``rho >= 0`` with FISTA, then renormalises the trace.
    """
    labels = list(expectations)
    n = len(labels[0])
    dim = 1 << n
    a = np.array([pauli_matrix(p).ravel() for p in labels]) / np.sqrt(dim)
    y = np.array([expectations[p] for p in labels]) / np.sqrt(dim)
    # Distinct Paulis are orthogonal with unit norm here, so the Lipschitz
    # constant of the gradient equals one.
    x = np.zeros((dim, dim), dtype=complex)
    z, theta = x.copy(), 1.0
    for _ in range(max_iter):
        residual = np.real(a.conj() @ z.ravel()) - y
        grad = (residual @ a).reshape(dim, dim)
        w, v = np.linalg.eigh(z - grad)
        x_next = (v * np.clip(w - tau, 0, None)) @ v.conj().T
        theta_next = (1 + np.sqrt(1 + 4 * theta**2)) / 2
        z = x_next + (theta - 1) / theta_next * (x_next - x)
        done = np.linalg.norm(x_next - x) < 1e-9
        x, theta = x_next, theta_next
        if done:
            break
    trace = np.trace(x).real
    if trace <= 0:
        return np.eye(dim, dtype=complex) / dim
    return x / trace


def bootstrap_fidelity(
    data: TomographyData,
    target: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Non-parametric bootstrap of the fidelity of the projected estimate."""
    shots = data.counts.sum(axis=1).astype(int)
    freq = data.frequencies()
    values = []
    for _ in range(replicates):
        counts = np.array([rng.multinomial(s, f) for s, f in zip(shots, freq)], float)
        resampled = TomographyData(data.settings, counts)
        values.append(fidelity(project_to_density(linear_inversion(resampled)), target))
    return np.array(values)
