"""DP-SGD training loop: Poisson sampling, per-sample clipping, Gaussian noise."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .accountant import compute_eps


@dataclass
class DPSGDConfig:
    """Hyper-parameters of a DP-SGD run.

    ``noise_multiplier = 0`` with ``clip = inf`` gives ordinary (non-private) SGD.
    ``adaptive_clip`` enables quantile-tracking clipping (Andrew et al. 2021).
    """
    lr: float = 0.5
    clip: float = 1.0
    noise_multiplier: float = 1.0
    sample_rate: float = 0.05
    steps: int = 200
    delta: float = 1e-5
    adaptive_clip: bool = False
    target_quantile: float = 0.5
    clip_lr: float = 0.2
    seed: int = 0


@dataclass
class TrainResult:
    eps: float
    losses: list[float] = field(default_factory=list)
    clips: list[float] = field(default_factory=list)


def clip_rows(g: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale each row to L2 norm <= c; returns clipped rows and original norms."""
    norms = np.linalg.norm(g, axis=1)
    scale = np.minimum(1.0, c / np.maximum(norms, 1e-12))
    return g * scale[:, None], norms


class DPSGDTrainer:
    """Trains ``model`` (anything with ``params`` and ``per_sample_grads``) with DP-SGD."""

    def __init__(self, model, config: DPSGDConfig):
        self.model, self.cfg = model, config

    def fit(self, x: np.ndarray, y: np.ndarray) -> TrainResult:
        cfg, n = self.cfg, len(x)
        rng = np.random.default_rng(cfg.seed)
        clip = cfg.clip
        res = TrainResult(eps=float("inf"))
        for _ in range(cfg.steps):
            mask = rng.random(n) < cfg.sample_rate           # Poisson sampling
            expected = cfg.sample_rate * n
            xb, yb = x[mask], y[mask]
            if len(xb):
                g, norms = clip_rows(self.model.per_sample_grads(xb, yb), clip)
                gsum = g.sum(0)
            else:
                gsum, norms = np.zeros_like(self.model.params), np.zeros(0)
            noise = rng.normal(scale=cfg.noise_multiplier * clip, size=gsum.shape)
            self.model.params -= cfg.lr * (gsum + noise) / expected
            if cfg.adaptive_clip:
                # noisy fraction of samples with norm <= clip, geometric clip update
                below = float((norms <= clip).sum()) + rng.normal(scale=cfg.noise_multiplier * 2.0)
                frac = np.clip(below / expected, 0.0, 1.0)
                clip *= float(np.exp(-cfg.clip_lr * (frac - cfg.target_quantile)))
            res.clips.append(clip)
            res.losses.append(float(self.model.losses(x, y).mean()))
        if cfg.noise_multiplier > 0:
            res.eps = compute_eps(cfg.sample_rate, cfg.noise_multiplier, cfg.steps, cfg.delta)
        return res

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        return float((self.model.predict(x) == y).mean())
