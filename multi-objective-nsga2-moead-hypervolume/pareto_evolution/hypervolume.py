"""Hypervolume indicator: exact 2-D sweep, exact N-D slicing (HSO) and Monte-Carlo estimate."""
from __future__ import annotations

import numpy as np

from .pareto import non_dominated_mask


def _prepare(points: np.ndarray, ref: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    pts = pts[np.all(pts < ref, axis=1)]
    if pts.size == 0:
        return pts.reshape(0, len(ref))
    return pts[non_dominated_mask(pts)]


def hypervolume_2d(points: np.ndarray, ref: np.ndarray) -> float:
    """Exact 2-D hypervolume dominated by ``points`` w.r.t. ``ref`` in O(N log N)."""
    ref = np.asarray(ref, dtype=float)
    pts = _prepare(points, ref)
    if len(pts) == 0:
        return 0.0
    pts = pts[np.argsort(pts[:, 0])]
    hv, prev_y = 0.0, ref[1]
    for x, y in pts:
        if y < prev_y:
            hv += (ref[0] - x) * (prev_y - y)
            prev_y = y
    return float(hv)


def hypervolume(points: np.ndarray, ref: np.ndarray) -> float:
    """Exact hypervolume in any dimension via recursive slicing on the last objective."""
    ref = np.asarray(ref, dtype=float)
    pts = _prepare(points, ref)
    if len(pts) == 0:
        return 0.0
    return _hso(pts, ref)


def _hso(pts: np.ndarray, ref: np.ndarray) -> float:
    m = len(ref)
    if m == 1:
        return float(ref[0] - pts[:, 0].min())
    if m == 2:
        return hypervolume_2d(pts, ref)
    order = np.argsort(pts[:, -1])
    pts = pts[order]
    total = 0.0
    for i in range(len(pts)):
        upper = pts[i + 1, -1] if i + 1 < len(pts) else ref[-1]
        depth = upper - pts[i, -1]
        if depth <= 0:
            continue
        slab = _prepare(pts[: i + 1, :-1], ref[:-1])
        total += depth * _hso(slab, ref[:-1]) if len(slab) else 0.0
    return float(total)


def hypervolume_mc(points: np.ndarray, ref: np.ndarray, n_samples: int = 100_000,
                   seed: int = 0) -> float:
    """Monte-Carlo hypervolume estimate (useful for many objectives)."""
    ref = np.asarray(ref, dtype=float)
    pts = _prepare(points, ref)
    if len(pts) == 0:
        return 0.0
    lo = pts.min(axis=0)
    rng = np.random.default_rng(seed)
    s = lo + rng.random((n_samples, len(ref))) * (ref - lo)
    hit = np.zeros(n_samples, dtype=bool)
    for p in pts:
        hit |= np.all(s >= p, axis=1)
    return float(hit.mean() * np.prod(ref - lo))
