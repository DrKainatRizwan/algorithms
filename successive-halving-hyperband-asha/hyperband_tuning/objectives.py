"""Benchmark objectives exposing a budget (fidelity) parameter.

Every objective is deterministic: the same ``(config, budget)`` pair always
returns the same loss, so strategies can be compared without noise from the
harness itself.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Protocol

import numpy as np

from .spaces import LogUniform, SearchSpace, Uniform, IntUniform, Choice


def config_key(config: dict[str, Any]) -> str:
    """Stable string identity of a configuration."""
    return ";".join(f"{k}={config[k]!r}" for k in sorted(config))


def _seed_from(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little")


class Objective(Protocol):
    """Minimal interface required by the search algorithms."""

    space: SearchSpace
    max_budget: float

    def __call__(self, config: dict[str, Any], budget: float) -> float: ...


class CurveBenchmark:
    """Synthetic learning-curve benchmark.

    ``loss(c, b) = f(c) + a(c) * b^(-alpha(c)) + noise``

    where ``f`` is a smooth bowl in (log learning rate, regularisation, depth),
    ``a`` and ``alpha`` control how slowly the configuration converges.  Some
    configurations are deliberately *slow starters* (small ``alpha`` and low
    asymptote), which makes early stopping non-trivial.
    """

    def __init__(self, max_budget: float = 81.0, noise: float = 0.01, seed: int = 0) -> None:
        self.space = SearchSpace({
            "lr": LogUniform(1e-4, 1.0),
            "reg": Uniform(0.0, 1.0),
            "depth": IntUniform(1, 8),
        })
        self.max_budget = float(max_budget)
        self.noise = noise
        self.seed = seed

    # Location of the optimum (for regret computations).
    OPT_LOG_LR = math.log(0.02)
    OPT_REG = 0.3
    OPT_DEPTH = 5

    def asymptote(self, config: dict[str, Any]) -> float:
        dl = (math.log(config["lr"]) - self.OPT_LOG_LR) / 2.0
        dr = config["reg"] - self.OPT_REG
        dd = (config["depth"] - self.OPT_DEPTH) / 4.0
        return 0.1 + 0.5 * dl * dl + 0.8 * dr * dr + 0.3 * dd * dd

    def rate(self, config: dict[str, Any]) -> float:
        # Small learning rates converge slowly; deeper nets also converge slower.
        slow = 1.0 - self.space.params["lr"].to_unit(config["lr"])
        return max(0.15, 1.2 - 0.9 * slow - 0.03 * config["depth"])

    def amplitude(self, config: dict[str, Any]) -> float:
        return 1.0 + 0.5 * config["reg"]

    def optimum(self) -> float:
        return 0.1  # asymptote at the best configuration, as budget -> infinity

    def __call__(self, config: dict[str, Any], budget: float) -> float:
        if budget <= 0:
            raise ValueError("budget must be positive")
        rng = np.random.default_rng(_seed_from(self.seed, config_key(config), budget))
        curve = self.asymptote(config) + self.amplitude(config) * budget ** (-self.rate(config))
        return float(curve + self.noise * rng.standard_normal())


class LogisticTask:
    """Real training task: logistic regression with momentum SGD, budget = epochs.

    Training is resumable: per-epoch shuffling is seeded by ``(config, epoch)``
    so continuing from a checkpoint reproduces a from-scratch run exactly.  The
    returned loss is the validation cross-entropy.
    """

    def __init__(self, n_train: int = 400, n_val: int = 400, dim: int = 20,
                 max_budget: float = 27.0, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        w_true = rng.standard_normal(dim)
        scale = np.exp(rng.uniform(-1.0, 1.0, size=dim))  # ill-conditioned features
        def make(n: int) -> tuple[np.ndarray, np.ndarray]:
            x = rng.standard_normal((n, dim)) * scale
            p = 1.0 / (1.0 + np.exp(-(x @ w_true) / 2.0))
            return x, (rng.uniform(size=n) < p).astype(float)
        self.x_tr, self.y_tr = make(n_train)
        self.x_va, self.y_va = make(n_val)
        self.space = SearchSpace({
            "lr": LogUniform(1e-4, 1.0),
            "l2": LogUniform(1e-6, 1e-1),
            "momentum": Uniform(0.0, 0.95),
            "batch": Choice([8, 16, 32, 64, 128]),
        })
        self.max_budget = float(max_budget)
        self.seed = seed
        self._ckpt: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
        self.epochs_trained = 0  # total epochs of actual computation

    @staticmethod
    def _loss(w: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        z = x @ w
        # numerically stable binary cross-entropy with logits
        return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))

    def __call__(self, config: dict[str, Any], budget: float) -> float:
        epochs = int(round(budget))
        if epochs < 1:
            raise ValueError("budget must be at least one epoch")
        key = config_key(config)
        done, w, v = self._ckpt.get(key, (0, np.zeros(self.x_tr.shape[1]), np.zeros(self.x_tr.shape[1])))
        if done > epochs:  # asked for an earlier point than the checkpoint: restart
            done, w, v = 0, np.zeros_like(w), np.zeros_like(v)
        n, bs = len(self.y_tr), int(config["batch"])
        for ep in range(done, epochs):
            order = np.random.default_rng(_seed_from(self.seed, key, ep)).permutation(n)
            for s in range(0, n, bs):
                idx = order[s:s + bs]
                xb, yb = self.x_tr[idx], self.y_tr[idx]
                p = 1.0 / (1.0 + np.exp(-np.clip(xb @ w, -30, 30)))
                g = xb.T @ (p - yb) / len(idx) + config["l2"] * w
                v = config["momentum"] * v - config["lr"] * g
                w = w + v
            self.epochs_trained += 1
        self._ckpt[key] = (epochs, w, v)
        loss = self._loss(w, self.x_va, self.y_va)
        return loss if math.isfinite(loss) else 1e6
