"""Standard, adversarial and interval-bound (certified) training, plus datasets."""

from __future__ import annotations

import numpy as np

from .bounds import ibp_bounds
from .network import Network, robustness_specs


def make_moons(n: int, noise: float = 0.08, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved half circles, scaled to roughly ``[-1, 1]^2``."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    t = rng.uniform(0, np.pi, n)
    x = np.where(y[:, None] == 0,
                 np.stack([np.cos(t), np.sin(t)], 1),
                 np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1))
    return (x - [0.5, 0.25]) / 1.5 + rng.normal(0, noise, (n, 2)), y


def make_glyphs(n: int, noise: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Noisy 6x6 images of three glyphs (cross, square, diagonal), in ``[0, 1]``."""
    templates = np.zeros((3, 6, 6))
    templates[0, 2:4, :] = templates[0, :, 2:4] = 1
    templates[1, [0, 5], :] = templates[1, :, [0, 5]] = 1
    templates[2] = np.eye(6) + np.eye(6, k=1)
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    x = 0.15 + 0.7 * templates[y].reshape(n, 36) + rng.normal(0, noise, (n, 36))
    return np.clip(x, 0, 1), y


def _softmax_grad(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(shifted)
    p /= p.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = float(-np.log(p[rows, y] + 1e-12).mean())
    p[rows, y] -= 1
    return loss, p / len(y)


def natural_gradients(net: Network, x: np.ndarray, y: np.ndarray):
    """Cross-entropy loss, weight and bias gradients, and input gradients."""
    activations = [x]
    for w, b in zip(net.weights[:-1], net.biases[:-1]):
        activations.append(np.maximum(activations[-1] @ w.T + b, 0))
    logits = activations[-1] @ net.weights[-1].T + net.biases[-1]
    loss, g = _softmax_grad(logits, y)
    dw, db = [None] * net.depth, [None] * net.depth
    for j in range(net.depth - 1, -1, -1):
        dw[j], db[j] = g.T @ activations[j], g.sum(axis=0)
        g = g @ net.weights[j]
        if j:
            g = g * (activations[j] > 0)
    return loss, dw, db, g


def ibp_gradients(net: Network, x: np.ndarray, y: np.ndarray, epsilon: float):
    """Loss and gradients of cross-entropy on the IBP worst-case margins.

    The last affine layer is merged with the margin matrix ("elision"), which
    is considerably tighter than bounding each logit separately.
    """
    k = net.output_dim
    mids, rads, raw = [x], [np.full_like(x, epsilon)], []
    for w, b in zip(net.weights[:-1], net.biases[:-1]):
        centre = mids[-1] @ w.T + b
        spread = rads[-1] @ np.abs(w).T
        lo, hi = centre - spread, centre + spread
        raw.append((lo, hi))
        mids.append((np.maximum(lo, 0) + np.maximum(hi, 0)) / 2)
        rads.append((np.maximum(hi, 0) - np.maximum(lo, 0)) / 2)

    # C[n] maps logits to (f_k - f_y), so -lower(f_y - f_k) is an adversarial logit.
    C = np.eye(k)[None, :, :] - np.eye(k)[y][:, None, :]
    W = C @ net.weights[-1]                       # (batch, k, width)
    bias = C @ net.biases[-1]
    worst = (np.einsum("nkh,nh->nk", W, mids[-1]) +
             np.einsum("nkh,nh->nk", np.abs(W), rads[-1]) + bias)
    loss, g = _softmax_grad(worst, y)

    dw, db = [None] * net.depth, [None] * net.depth
    dW = (np.einsum("nk,nh->nkh", g, mids[-1]) +
          np.einsum("nk,nh->nkh", g, rads[-1]) * np.sign(W))
    dw[-1] = np.einsum("nkc,nkh->ch", C, dW)
    db[-1] = np.einsum("nk,nkc->c", g, C)
    g_mid = np.einsum("nk,nkh->nh", g, W)
    g_rad = np.einsum("nk,nkh->nh", g, np.abs(W))
    for j in range(net.depth - 2, -1, -1):
        lo, hi = raw[j]
        g_lo = (g_mid - g_rad) / 2 * (lo > 0)
        g_hi = (g_mid + g_rad) / 2 * (hi > 0)
        g_centre, g_spread = g_lo + g_hi, g_hi - g_lo
        w = net.weights[j]
        dw[j] = g_centre.T @ mids[j] + (g_spread.T @ rads[j]) * np.sign(w)
        db[j] = g_centre.sum(axis=0)
        g_mid, g_rad = g_centre @ w, g_spread @ np.abs(w)
    return loss, dw, db


def train(net: Network, x: np.ndarray, y: np.ndarray, method: str = "natural",
          epsilon: float = 0.0, epochs: int = 40, batch: int = 64,
          lr: float = 0.01, seed: int = 0) -> list[float]:
    """Adam training in place; returns the mean loss of each epoch.

    ``method``: ``"natural"``, ``"pgd"`` (adversarial) or ``"ibp"``.  For IBP
    the radius and the robust loss weight ramp up over the middle of training.
    """
    if method not in ("natural", "pgd", "ibp"):
        raise ValueError(f"unknown training method {method!r}")
    rng = np.random.default_rng(seed)
    params = net.weights + net.biases
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    history, t = [], 0
    for epoch in range(epochs):
        ramp = float(np.clip((epoch / max(epochs - 1, 1) - 0.1) / 0.5, 0, 1))
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), batch):
            idx = order[start: start + batch]
            xb, yb = x[idx], y[idx]
            if method == "pgd":
                adv = xb + rng.uniform(-epsilon, epsilon, xb.shape)
                for _ in range(7):
                    g = natural_gradients(net, adv, yb)[3]
                    adv = np.clip(adv + epsilon / 3 * np.sign(g), xb - epsilon, xb + epsilon)
                xb = adv
            loss, dw, db, _ = natural_gradients(net, xb, yb)
            if method == "ibp" and ramp > 0:
                r_loss, rw, rb = ibp_gradients(net, x[idx], yb, ramp * epsilon)
                mix = 0.8 * ramp
                loss = (1 - mix) * loss + mix * r_loss
                dw = [(1 - mix) * a + mix * b for a, b in zip(dw, rw)]
                db = [(1 - mix) * a + mix * b for a, b in zip(db, rb)]
            grads = dw + db
            norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
            scale = min(1.0, 10.0 / (norm + 1e-12))
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g = g * scale
                m1[i] = 0.9 * m1[i] + 0.1 * g
                m2[i] = 0.999 * m2[i] + 0.001 * g * g
                p -= lr * (m1[i] / (1 - 0.9 ** t)) / (np.sqrt(m2[i] / (1 - 0.999 ** t)) + 1e-8)
            losses.append(loss)
        history.append(float(np.mean(losses)))
    return history


def certified_accuracy(net: Network, x: np.ndarray, y: np.ndarray, epsilon: float) -> float:
    """Fraction of points proven robust and correct by IBP with elision."""
    proven = 0
    for xi, yi in zip(x, y):
        lo, hi = xi - epsilon, xi + epsilon
        if net.depth > 1:
            l, u = ibp_bounds(net, lo, hi)[-2]
            lo, hi = np.maximum(l, 0), np.maximum(u, 0)
        ok = True
        for spec in robustness_specs(int(yi), net.output_dim):
            w = spec.c @ net.weights[-1]
            value = np.minimum(w * lo, w * hi).sum() + spec.c @ net.biases[-1] + spec.d
            ok &= value > 0
        proven += ok
    return proven / len(x)
