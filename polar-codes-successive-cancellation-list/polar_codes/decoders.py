"""Successive-cancellation (SC) and successive-cancellation list (SCL) decoding.

Both decoders walk the polar recursion tree.  For a node with channel LLRs
``(L1, L2)`` for the two halves of the codeword ``x = (xa ^ xb, xb)``:

* left child (``u_a``) sees ``f(L1, L2)`` (the "minus" channel),
* right child (``u_b``) sees ``g(L1, L2, xa) = L2 + (-1)^xa L1`` (the "plus" channel).

The SCL decoder evaluates all surviving paths at once as rows of 2-D arrays;
forking and pruning only happen at leaves (information bits), where the
``list_size`` paths with smallest path metric are kept.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transform import log2_int

_CLIP = 60.0


def f_minsum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Min-sum check-node update ``sign(a)sign(b)min(|a|,|b|)``."""
    return np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))


def f_exact(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact check-node update ``2 atanh(tanh(a/2) tanh(b/2))`` in a stable form."""
    return (np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
            + np.logaddexp(0.0, -np.abs(a + b)) - np.logaddexp(0.0, -np.abs(a - b)))


def g_update(a: np.ndarray, b: np.ndarray, xa: np.ndarray) -> np.ndarray:
    """Variable-node update given the partial-sum bits ``xa``."""
    return b + (1.0 - 2.0 * xa) * a


def _check_inputs(llr: np.ndarray, frozen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    llr = np.asarray(llr, dtype=float)
    frozen = np.asarray(frozen, dtype=bool)
    if llr.ndim != 1 or frozen.shape != llr.shape:
        raise ValueError("llr and frozen mask must be 1-D arrays of equal length")
    log2_int(len(llr))
    return llr, frozen


def sc_decode(llr: np.ndarray, frozen: np.ndarray, exact: bool = False) -> np.ndarray:
    """Plain SC decoding; returns the estimated ``u`` vector (frozen bits are 0).

    ``frozen`` is True for frozen positions.  ``exact`` selects the exact
    check-node rule instead of min-sum.
    """
    llr, frozen = _check_inputs(llr, frozen)
    f = f_exact if exact else f_minsum

    def rec(L: np.ndarray, fz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(L)
        if n == 1:
            u = np.uint8(0 if (fz[0] or L[0] >= 0) else 1)
            return np.array([u], dtype=np.uint8), np.array([u], dtype=np.uint8)
        h = n // 2
        ua, xa = rec(f(L[:h], L[h:]), fz[:h])
        ub, xb = rec(g_update(L[:h], L[h:], xa), fz[h:])
        return np.concatenate([ua, ub]), np.concatenate([xa ^ xb, xb])

    return rec(llr, frozen)[0]


@dataclass
class ListResult:
    """Surviving paths of an SCL run, sorted by increasing path metric."""

    u: np.ndarray        # (P, N) uint8 decisions, frozen positions are 0
    metric: np.ndarray   # (P,) path metrics (smaller is better)


def scl_decode(llr: np.ndarray, frozen: np.ndarray, list_size: int = 8,
               exact: bool = False) -> ListResult:
    """List decoding with ``list_size`` paths.

    With ``exact=True`` the check-node rule and the path metric
    ``log(1 + exp(-s L))`` are exact, so a list of size ``2**K`` yields the
    maximum-likelihood codeword.  Otherwise min-sum and the hard-penalty
    metric ``|L| * [sign mismatch]`` are used.
    """
    llr, frozen = _check_inputs(llr, frozen)
    if list_size < 1:
        raise ValueError("list_size must be positive")
    f = f_exact if exact else f_minsum

    def penalty(L: np.ndarray, bit: int) -> np.ndarray:
        s = 1.0 - 2.0 * bit
        if exact:
            return np.logaddexp(0.0, -s * L)
        return np.where(s * L < 0, np.abs(L), 0.0)

    def rec(L: np.ndarray, pm: np.ndarray, fz: np.ndarray):
        """Return (u, x, pm, src) for the surviving paths of this subtree."""
        P, n = L.shape
        if n == 1:
            col = L[:, 0]
            if fz[0]:
                zeros = np.zeros((P, 1), dtype=np.uint8)
                return zeros, zeros.copy(), pm + penalty(col, 0), np.arange(P)
            cand = np.concatenate([pm + penalty(col, 0), pm + penalty(col, 1)])
            keep = np.argsort(cand, kind="stable")[:list_size]
            src = keep % P
            bits = (keep // P).astype(np.uint8).reshape(-1, 1)
            return bits, bits.copy(), cand[keep], src
        h = n // 2
        L1, L2 = L[:, :h], L[:, h:]
        ua, xa, pm, sa = rec(f(L1, L2), pm, fz[:h])
        L1, L2 = L1[sa], L2[sa]
        ub, xb, pm, sb = rec(g_update(L1, L2, xa), pm, fz[h:])
        xa, ua = xa[sb], ua[sb]
        return (np.concatenate([ua, ub], axis=1), np.concatenate([xa ^ xb, xb], axis=1),
                pm, sa[sb])

    u, _, pm, _ = rec(np.clip(llr, -_CLIP, _CLIP)[None, :], np.zeros(1), frozen)
    order = np.argsort(pm, kind="stable")
    return ListResult(u=u[order], metric=pm[order])
