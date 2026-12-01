"""Policy-evaluation algorithms with linear function approximation.

Every function consumes a single :class:`Episode` and a weight vector and
returns the updated weights, so the forward view (lambda-return), the
backward view (eligibility traces) and the exactly-equivalent online
variants can be compared line by line.
"""
from __future__ import annotations

import numpy as np

from .envs import Episode


def _pad(X: np.ndarray) -> np.ndarray:
    """Append the all-zero terminal feature row."""
    return np.vstack([X, np.zeros((1, X.shape[1]))])


def lambda_returns(ep: Episode, w: np.ndarray, gamma: float, lam: float) -> np.ndarray:
    """Offline lambda-returns ``G^lambda_t`` for every step of an episode.

    Uses the backward recursion
    ``G_t = R_{t+1} + gamma * ((1-lam) * v(S_{t+1}) + lam * G_{t+1})``
    with ``G_T = 0`` and ``v(terminal) = 0``.
    """
    Xp = _pad(ep.X)
    T = len(ep)
    v = Xp @ w
    G = np.zeros(T)
    nxt = 0.0
    for t in range(T - 1, -1, -1):
        nxt = ep.R[t] + gamma * ((1 - lam) * v[t + 1] + lam * nxt)
        G[t] = nxt
    return G


def offline_lambda_return(ep: Episode, w: np.ndarray, alpha: float,
                          gamma: float, lam: float) -> np.ndarray:
    """Forward view: update once at the end of the episode."""
    G = lambda_returns(ep, w, gamma, lam)
    err = G - ep.X @ w
    return w + alpha * (ep.X.T @ err)


def td_lambda(ep: Episode, w: np.ndarray, alpha: float, gamma: float,
              lam: float, trace: str = "accumulating",
              offline: bool = False) -> np.ndarray:
    """Backward-view TD(lambda).

    ``trace`` is ``"accumulating"`` or ``"replacing"`` (the latter assumes
    binary features).  With ``offline=True`` the weights stay fixed during
    the episode and the summed increments are applied at its end; with
    accumulating traces this equals :func:`offline_lambda_return` exactly.
    """
    if trace not in ("accumulating", "replacing"):
        raise ValueError(f"unknown trace type {trace!r}")
    Xp = _pad(ep.X)
    w = w.copy()
    z = np.zeros_like(w)
    delta_w = np.zeros_like(w)
    for t in range(len(ep)):
        x, x2 = Xp[t], Xp[t + 1]
        delta = ep.R[t] + gamma * (w @ x2) - w @ x
        z *= gamma * lam
        if trace == "accumulating":
            z += x
        else:
            z = np.maximum(z, x)
        if offline:
            delta_w += alpha * delta * z
        else:
            w += alpha * delta * z
    return w + delta_w if offline else w


def true_online_td_lambda(ep: Episode, w: np.ndarray, alpha: float,
                          gamma: float, lam: float) -> np.ndarray:
    """True online TD(lambda) with dutch traces (van Seijen & Sutton 2014)."""
    Xp = _pad(ep.X)
    w = w.copy()
    z = np.zeros_like(w)
    v_old = 0.0
    for t in range(len(ep)):
        x, x2 = Xp[t], Xp[t + 1]
        v, v2 = w @ x, w @ x2
        delta = ep.R[t] + gamma * v2 - v
        z = gamma * lam * z + (1.0 - alpha * gamma * lam * (z @ x)) * x
        w = w + alpha * (delta + v - v_old) * z - alpha * (v - v_old) * x
        v_old = v2
    return w


def online_lambda_return(ep: Episode, w0: np.ndarray, alpha: float,
                         gamma: float, lam: float) -> np.ndarray:
    """Reference *online lambda-return algorithm* (O(T^3) per episode).

    For each horizon ``h`` the sequence ``w^h_0 .. w^h_h`` is recomputed
    from scratch against the horizon-truncated lambda-return; the actual
    weights are ``w_h = w^h_h``.  True online TD(lambda) reproduces these
    weights exactly with O(d) work per step.
    """
    Xp = _pad(ep.X)
    T = len(ep)
    finals = [w0.copy()]  # finals[k] = w_k = w^k_k
    for h in range(1, T + 1):
        wh = w0.copy()
        for t in range(h):
            # Truncated lambda-return G^{lambda|h}_t.
            g_lam = 0.0
            ret = 0.0  # discounted reward sum up to step t+n
            for n in range(1, h - t + 1):
                ret += gamma ** (n - 1) * ep.R[t + n - 1]
                g_n = ret + gamma ** n * (finals[t + n - 1] @ Xp[t + n])
                if n < h - t:
                    g_lam += (1 - lam) * lam ** (n - 1) * g_n
                else:
                    g_lam += lam ** (h - t - 1) * g_n
            wh = wh + alpha * (g_lam - wh @ Xp[t]) * Xp[t]
        finals.append(wh)
    return finals[T]


def n_step_td(ep: Episode, w: np.ndarray, alpha: float, gamma: float,
              n: int) -> np.ndarray:
    """On-line n-step TD prediction with linear features."""
    Xp = _pad(ep.X)
    T = len(ep)
    w = w.copy()
    for t in range(T):
        end = min(t + n, T)
        G = sum(gamma ** (k - t) * ep.R[k] for k in range(t, end))
        G += gamma ** (end - t) * (w @ Xp[end])
        w += alpha * (G - w @ Xp[t]) * Xp[t]
    return w


def rms_error(w: np.ndarray, v_true: np.ndarray) -> float:
    """Root-mean-square error against known state values (one-hot features)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.sqrt(np.mean((w - v_true) ** 2)))
