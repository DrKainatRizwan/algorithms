"""Quality indicators comparing an approximation set with a reference front."""
from __future__ import annotations

import numpy as np


def _pdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))


def gd(approx: np.ndarray, reference: np.ndarray) -> float:
    """Generational distance: mean distance from approximation to the reference front."""
    return float(_pdist(approx, reference).min(axis=1).mean())


def igd(approx: np.ndarray, reference: np.ndarray) -> float:
    """Inverted generational distance: mean distance from reference points to the set."""
    return float(_pdist(reference, approx).min(axis=1).mean())


def spacing(approx: np.ndarray) -> float:
    """Schott's spacing metric (0 means perfectly even nearest-neighbour spacing)."""
    if len(approx) < 3:
        return 0.0
    d = _pdist(approx, approx)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return float(np.sqrt(((nn - nn.mean()) ** 2).sum() / (len(nn) - 1)))
