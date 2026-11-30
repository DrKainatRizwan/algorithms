"""Composite differentiable functions built from :class:`Tensor` primitives."""
from __future__ import annotations

import numpy as np

from .tensor import Tensor


def logsumexp(x: Tensor, axis: int = -1, keepdims: bool = False) -> Tensor:
    """Numerically stable log-sum-exp (the max shift is treated as a constant)."""
    shift = Tensor(x.data.max(axis=axis, keepdims=True))
    out = ((x - shift).exp().sum(axis=axis, keepdims=True)).log() + shift
    if not keepdims:
        out = out.reshape(tuple(s for i, s in enumerate(out.shape) if i != axis % out.ndim))
    return out


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    return x - logsumexp(x, axis=axis, keepdims=True)


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    return log_softmax(x, axis).exp()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean negative log-likelihood for integer class ``targets``."""
    targets = np.asarray(targets, dtype=int)
    logp = log_softmax(logits, axis=-1)
    picked = logp[np.arange(len(targets)), targets]
    return -picked.mean()


def mse_loss(pred: Tensor, target) -> Tensor:
    diff = pred - Tensor._wrap(target)
    return (diff * diff).mean()


def binary_cross_entropy_with_logits(logits: Tensor, y: np.ndarray) -> Tensor:
    """Stable BCE: mean(softplus(z) - y z)."""
    y = np.asarray(y, dtype=float)
    z = logits
    softplus = (z.relu()) + ((-z.abs()).exp() + 1.0).log()
    return (softplus - z * y).mean()


def gelu(x: Tensor) -> Tensor:
    """tanh approximation of GELU."""
    c = np.sqrt(2.0 / np.pi)
    return x * 0.5 * (((x + x ** 3 * 0.044715) * c).tanh() + 1.0)
