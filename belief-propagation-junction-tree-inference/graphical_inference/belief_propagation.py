"""Sum-product and max-product belief propagation on factor graphs.

On a tree-structured factor graph the algorithm is exact. On graphs with
cycles it becomes *loopy* BP: an iterative approximation whose fixed points
are stationary points of the Bethe free energy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .factors import Factor
from .model import DiscreteModel


@dataclass
class BPResult:
    """Outcome of a BP run."""

    converged: bool
    iterations: int
    residuals: list[float] = field(default_factory=list)


class BeliefPropagation:
    """Flooding-schedule BP on a :class:`DiscreteModel` viewed as a factor graph.

    Parameters
    ----------
    mode:
        ``"sum"`` for marginals / partition function, ``"max"`` for
        max-marginals and MAP decoding.
    damping:
        Message update ``m <- (1-d) m_new + d m_old``. Zero is undamped.
    """

    def __init__(self, model: DiscreteModel, evidence: Mapping[int, int] | None = None,
                 mode: str = "sum", damping: float = 0.0):
        if mode not in ("sum", "max"):
            raise ValueError("mode must be 'sum' or 'max'")
        if not 0.0 <= damping < 1.0:
            raise ValueError("damping must be in [0, 1)")
        self.original = model
        self.evidence = dict(evidence or {})
        self.model = model.with_evidence(self.evidence)
        self.mode = mode
        self.damping = damping
        # Only factors with a non-empty scope take part in message passing.
        self.factors = [f for f in self.model.factors if f.vars]
        self._scalar = float(np.prod([float(f.table) for f in self.model.factors if not f.vars]))
        self.var_nbrs: dict[int, list[int]] = {v: [] for v in self.model.cards}
        for a, f in enumerate(self.factors):
            for v in f.vars:
                self.var_nbrs[v].append(a)
        self.f2v: dict[tuple[int, int], np.ndarray] = {}
        self.v2f: dict[tuple[int, int], np.ndarray] = {}
        for a, f in enumerate(self.factors):
            for v in f.vars:
                u = np.full(self.model.cards[v], 1.0 / self.model.cards[v])
                self.f2v[(a, v)] = u.copy()
                self.v2f[(v, a)] = u.copy()
        self.result: BPResult | None = None

    # ------------------------------------------------------------------
    def _var_to_factor(self, v: int, a: int) -> np.ndarray:
        m = np.ones(self.model.cards[v])
        for b in self.var_nbrs[v]:
            if b != a:
                m = m * self.f2v[(b, v)]
        return m / m.sum()

    def _factor_to_var(self, a: int, v: int) -> np.ndarray:
        t = self.factors[a]
        for u in t.vars:
            if u != v:
                t = t.product(Factor([u], self.v2f[(u, a)]))
        others = [u for u in t.vars if u != v]
        t = t.marginalize(others) if self.mode == "sum" else t.maximize(others)
        return t.table / t.table.sum()

    def run(self, max_iters: int = 200, tol: float = 1e-10) -> BPResult:
        """Iterate synchronous updates until the largest message change < ``tol``."""
        residuals: list[float] = []
        converged = False
        it = 0
        for it in range(1, max_iters + 1):
            self.v2f = {(v, a): self._var_to_factor(v, a)
                        for v in self.var_nbrs for a in self.var_nbrs[v]}
            delta = 0.0
            new_f2v = {}
            for (a, v), old in self.f2v.items():
                new = self._factor_to_var(a, v)
                if self.damping:
                    new = (1 - self.damping) * new + self.damping * old
                    new = new / new.sum()
                delta = max(delta, float(np.abs(new - old).max()))
                new_f2v[(a, v)] = new
            self.f2v = new_f2v
            residuals.append(delta)
            if delta < tol:
                converged = True
                break
        self.result = BPResult(converged, it, residuals)
        return self.result

    # ------------------------------------------------------------------
    def belief(self, v: int) -> np.ndarray:
        """Normalised (max-)marginal belief of variable ``v``."""
        if v in self.evidence:
            b = np.zeros(self.original.cards[v])
            b[self.evidence[v]] = 1.0
            return b
        b = np.ones(self.model.cards[v])
        for a in self.var_nbrs[v]:
            b = b * self.f2v[(a, v)]
        return b / b.sum()

    def beliefs(self) -> dict[int, np.ndarray]:
        return {v: self.belief(v) for v in self.original.variables}

    def factor_belief(self, a: int) -> Factor:
        """Normalised belief over the scope of (non-trivial) factor ``a``."""
        t = self.factors[a]
        for u in t.vars:
            t = t.product(Factor([u], self.v2f[(u, a)]))
        return t.normalize()

    def map_assignment(self) -> dict[int, int]:
        """Decode a MAP assignment from max-marginals (``mode='max'``).

        Exact on trees when the maximiser is unique. Variables are decoded
        in order, each conditioned on those already fixed.
        """
        if self.mode != "max":
            raise ValueError("MAP decoding requires mode='max'")
        out: dict[int, int] = dict(self.evidence)
        for v in sorted(self.model.cards):
            b = np.ones(self.model.cards[v])
            for a in self.var_nbrs[v]:
                t = self.factors[a].reduce({u: out[u] for u in self.factors[a].vars if u in out})
                if v not in t.vars:   # cannot happen: v itself is never fixed yet
                    continue
                for u in t.vars:
                    if u != v:
                        t = t.product(Factor([u], self.v2f[(u, a)]))
                b = b * t.maximize([u for u in t.vars if u != v]).table
            out[v] = int(np.argmax(b))
        return out

    def log_partition_bethe(self) -> float:
        """Bethe approximation to ``log Z`` (exact on trees; sum mode only).

        ``log Z ~ sum_a <ln f_a - ln b_a>_{b_a} + sum_i (d_i - 1) <ln b_i>_{b_i}``,
        the negative Bethe free energy evaluated at the current beliefs.
        """
        if self.mode != "sum":
            raise ValueError("Bethe free energy requires sum mode")
        if self._scalar <= 0:
            return -np.inf
        eps = 1e-300
        total = 0.0
        for a, f in enumerate(self.factors):
            ba = self.factor_belief(a).table      # same axis order as f
            total += float((ba * (np.log(f.table + eps) - np.log(ba + eps))).sum())
        for v, nb in self.var_nbrs.items():
            bv = self.belief(v)
            total += (len(nb) - 1) * float((bv * np.log(bv + eps)).sum())
        return total + float(np.log(self._scalar))


def is_tree(model: DiscreteModel) -> bool:
    """True iff the factor graph of ``model`` is a forest."""
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, f in enumerate(model.factors):
        for v in f.vars:
            ra, rb = find(("f", a)), find(("v", v))
            if ra == rb:
                return False
            parent[ra] = rb
    return True


def exact_marginals_on_tree(model: DiscreteModel) -> dict[int, np.ndarray]:
    """Run BP to convergence on a tree and return the (exact) marginals."""
    if not is_tree(model):
        raise ValueError("factor graph contains a cycle")
    bp = BeliefPropagation(model)
    bp.run(max_iters=len(model.cards) + len(model.factors) + 2)
    return bp.beliefs()
