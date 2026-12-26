"""Query-time defences: input randomisation and stateful query monitoring."""

from __future__ import annotations

import numpy as np

from .oracle import Classifier, Oracle


class RandomisedInputOracle(Oracle):
    """Random noise defence: perturb every query with Gaussian noise.

    Finite-difference and accept/reject attacks compare nearly identical inputs,
    so small input noise corrupts the comparisons while barely moving accuracy.
    """

    def __init__(
        self, model: Classifier, noise: float, budget: int | None = None, seed: int = 0
    ) -> None:
        super().__init__(model, budget)
        self.noise = noise
        self._rng = np.random.default_rng(seed)

    def _respond(self, x: np.ndarray) -> np.ndarray:
        return self.model.logits(x + self.noise * self._rng.standard_normal(x.shape))


class StatefulDetector:
    """Flag query streams that are unusually self-similar (Chen et al., 2019).

    For each query the mean L2 distance to its ``k`` nearest predecessors in the
    buffer is compared with a threshold calibrated on benign traffic. After a
    detection the buffer is cleared, which models banning the account.
    """

    def __init__(self, k: int = 10, threshold: float = 0.0, window: int = 1000) -> None:
        self.k = k
        self.threshold = threshold
        self.window = window
        self.reset()

    def reset(self) -> None:
        """Forget all stored queries and detections."""
        self._buffer: np.ndarray | None = None
        self._size = 0
        self._head = 0
        self.seen = 0
        self.detections: list[int] = []

    def calibrate(self, benign: np.ndarray, false_positive_rate: float = 0.001) -> float:
        """Set the threshold to a low quantile of benign k-NN distances."""
        if len(benign) <= self.k:
            raise ValueError("need more than k benign samples")
        sq = (benign**2).sum(axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * benign @ benign.T, 0.0)
        np.fill_diagonal(d2, np.inf)
        knn = np.sqrt(np.sort(d2, axis=1)[:, : self.k]).mean(axis=1)
        self.threshold = float(np.quantile(knn, false_positive_rate))
        return self.threshold

    def observe(self, q: np.ndarray) -> bool:
        """Record one query and return ``True`` if it triggers a detection."""
        self.seen += 1
        if self._buffer is None:
            self._buffer = np.zeros((self.window, q.size))
        if self._size >= self.k:
            dist = np.linalg.norm(self._buffer[: self._size] - q, axis=1)
            if np.partition(dist, self.k - 1)[: self.k].mean() < self.threshold:
                self.detections.append(self.seen)
                self._size = self._head = 0
                return True
        self._buffer[self._head] = q
        self._head = (self._head + 1) % self.window
        self._size = min(self._size + 1, self.window)
        return False


class StatefulOracle(Oracle):
    """Oracle that passes every query through a :class:`StatefulDetector`.

    Answers are not altered; detections are recorded for later inspection.
    """

    def __init__(
        self, model: Classifier, detector: StatefulDetector, budget: int | None = None
    ) -> None:
        super().__init__(model, budget)
        self.detector = detector

    def _respond(self, x: np.ndarray) -> np.ndarray:
        for row in x:
            self.detector.observe(row)
        return self.model.logits(x)
