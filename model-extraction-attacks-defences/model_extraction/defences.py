"""Output perturbation defences and query-stream detection."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from .oracle import Predict


def rounded(predict: Predict, decimals: int) -> Predict:
    """Report probabilities with limited precision."""
    return lambda x: np.round(predict(x), decimals)


def top1_only(predict: Predict) -> Predict:
    """Reveal nothing but the predicted class, as a one-hot vector."""

    def answer(x: np.ndarray) -> np.ndarray:
        p = predict(x)
        return np.eye(p.shape[1])[p.argmax(1)]

    return answer


def noisy(predict: Predict, sigma: float, seed: int = 0) -> Predict:
    """Add Gaussian noise, renormalise, and keep the original top class."""
    rng = np.random.default_rng(seed)

    def answer(x: np.ndarray) -> np.ndarray:
        p = predict(x)
        q = np.clip(p + rng.normal(0.0, sigma, p.shape), 1e-6, None)
        return _keep_label(p, q)

    return answer


def reverse_sigmoid(predict: Predict, beta: float = 0.4, gamma: float = 0.2) -> Predict:
    """Deterministic deceptive perturbation of Lee et al. (2019)."""

    def answer(x: np.ndarray) -> np.ndarray:
        p = predict(x)
        clipped = np.clip(p, 1e-7, 1 - 1e-7)
        logit = np.log(clipped / (1 - clipped))
        shift = beta * (1.0 / (1.0 + np.exp(-gamma * logit)) - 0.5)
        return _keep_label(p, np.clip(p - shift, 1e-6, None))

    return answer


def _keep_label(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Normalise ``q`` and swap entries so its argmax matches that of ``p``."""
    q = q / q.sum(axis=1, keepdims=True)
    rows = np.arange(len(p))
    want, got = p.argmax(1), q.argmax(1)
    top, other = q[rows, got].copy(), q[rows, want].copy()
    q[rows, got], q[rows, want] = other, top
    return q


def shapiro_francia(sample: np.ndarray) -> float:
    """Shapiro-Francia W': squared correlation with expected normal order statistics."""
    n = len(sample)
    if n < 5:
        raise ValueError("need at least five observations")
    normal = NormalDist()
    scores = np.array([normal.inv_cdf((i - 0.375) / (n + 0.25)) for i in range(1, n + 1)])
    ordered = np.sort(sample)
    if ordered[0] == ordered[-1]:
        return 0.0
    return float(np.corrcoef(ordered, scores)[0, 1] ** 2)


class ExtractionDetector:
    """PRADA-style monitor of one client's query stream (Juuti et al. 2019).

    For every query the distance to the nearest earlier query of the same
    predicted class is recorded. Benign traffic gives roughly normal distances;
    synthetic or boundary-hugging queries do not.
    """

    def __init__(self, threshold: float = 0.9, min_samples: int = 50) -> None:
        self.threshold = threshold
        self.min_samples = min_samples
        self.distances: list[float] = []
        self._seen: dict[int, list[np.ndarray]] = {}

    def observe(self, x: np.ndarray, labels: np.ndarray) -> None:
        """Add a batch of queries and the classes returned for them."""
        for row, label in zip(x, labels):
            previous = self._seen.setdefault(int(label), [])
            if previous:
                gaps = np.linalg.norm(np.asarray(previous) - row, axis=1)
                self.distances.append(float(gaps.min()))
            previous.append(np.array(row, dtype=float))

    def statistic(self) -> float:
        """Current normality score (1.0 while there is too little data)."""
        if len(self.distances) < self.min_samples:
            return 1.0
        d = np.asarray(self.distances)
        d = d[np.abs(d - d.mean()) <= 3 * d.std() + 1e-12]
        return shapiro_francia(d)

    def is_attack(self) -> bool:
        """True when the distance distribution departs too far from normal."""
        return self.statistic() < self.threshold
