"""Toy surveillance-video background/foreground separation via PCP."""
from __future__ import annotations
import numpy as np
from .rpca import pcp_alm, RPCAResult


def synthetic_video(h: int, w: int, frames: int, seed: int = 0):
    """Static textured background with illumination drift and a moving bright square.

    Returns (matrix of shape (h*w, frames), foreground-mask matrix).
    """
    rng = np.random.default_rng(seed)
    bg = rng.random((h, w)) * 0.5 + 0.2
    D = np.zeros((h * w, frames)); F = np.zeros((h * w, frames), dtype=bool)
    for t in range(frames):
        frame = bg * (1.0 + 0.1 * np.sin(2 * np.pi * t / frames))
        mask = np.zeros((h, w), dtype=bool)
        x = int((w - 4) * t / max(frames - 1, 1))
        mask[h // 2 - 2:h // 2 + 2, x:x + 4] = True
        frame = np.where(mask, 1.0, frame)
        D[:, t] = frame.ravel(); F[:, t] = mask.ravel()
    return D, F


def background_foreground(D: np.ndarray, thresh: float = 0.15) -> tuple[RPCAResult, np.ndarray]:
    """Separate a pixels x frames matrix; foreground mask is |S| > thresh."""
    out = pcp_alm(D, max_iter=300, tol=1e-7)
    return out, np.abs(out.S) > thresh
