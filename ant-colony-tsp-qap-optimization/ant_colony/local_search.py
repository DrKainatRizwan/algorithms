"""Local search operators used to polish ant solutions."""
from __future__ import annotations

import numpy as np

from .problems import QAPInstance, TSPInstance


def two_opt(inst: TSPInstance, tour: np.ndarray, max_passes: int = 50) -> np.ndarray:
    """First-improvement 2-opt with a vectorised inner loop over the second edge."""
    t = np.array(tour)
    d = inst.dist
    n = len(t)
    for _ in range(max_passes):
        improved = False
        for i in range(n - 2):
            a, b = t[i], t[i + 1]
            js = np.arange(i + 2, n if i > 0 else n - 1)
            if len(js) == 0:
                continue
            c = t[js]
            e = t[(js + 1) % n]
            delta = d[a, c] + d[b, e] - d[a, b] - d[c, e]
            k = int(np.argmin(delta))
            if delta[k] < -1e-10:
                j = js[k]
                t[i + 1:j + 1] = t[i + 1:j + 1][::-1].copy()
                improved = True
        if not improved:
            break
    return t


def or_opt(inst: TSPInstance, tour: np.ndarray, max_seg: int = 3) -> np.ndarray:
    """Relocate segments of up to ``max_seg`` cities (both orientations) while it helps."""
    t = list(tour)
    d = inst.dist
    n = len(t)
    improved = True
    while improved:
        improved = False
        for L in range(1, max_seg + 1):
            for i in range(n):
                if n - L < 3:
                    break
                rot = t[i:] + t[:i]
                seg, rest = rot[:L], rot[L:]
                prev, nxt = rest[-1], rest[0]
                remove_gain = d[prev, seg[0]] + d[seg[-1], nxt] - d[prev, nxt]
                best, best_pos, best_rev = 1e-10, None, False
                for pos in range(len(rest) - 1):
                    u, v = rest[pos], rest[pos + 1]
                    base = d[u, v]
                    for rev in (False, True):
                        s0, s1 = (seg[-1], seg[0]) if rev else (seg[0], seg[-1])
                        gain = remove_gain - (d[u, s0] + d[s1, v] - base)
                        if gain > best:
                            best, best_pos, best_rev = gain, pos, rev
                if best_pos is not None:
                    s = seg[::-1] if best_rev else seg
                    t = rest[:best_pos + 1] + s + rest[best_pos + 1:]
                    improved = True
    return np.array(t)


def tsp_local_search(inst: TSPInstance, tour: np.ndarray) -> np.ndarray:
    """2-opt followed by Or-opt, repeated until neither improves."""
    t = np.asarray(tour)
    cur = inst.tour_length(t)
    while True:
        t = or_opt(inst, two_opt(inst, t))
        new = inst.tour_length(t)
        if new >= cur - 1e-10:
            return t
        cur = new


def qap_swap_search(inst: QAPInstance, perm: np.ndarray, rng: np.random.Generator,
                    max_passes: int = 20) -> np.ndarray:
    """Best-of-pass pairwise exchange descent using O(n) delta evaluation."""
    p = np.array(perm)
    n = len(p)
    for _ in range(max_passes):
        improved = False
        order = rng.permutation(n)
        for ii in range(n):
            r = order[ii]
            for s in order[ii + 1:]:
                if inst.swap_delta(p, r, s) < -1e-10:
                    p[r], p[s] = p[s], p[r]
                    improved = True
        if not improved:
            break
    return p
