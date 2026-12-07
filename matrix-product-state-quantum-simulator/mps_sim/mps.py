"""Matrix product state (MPS) with orthogonality-centre tracking and SVD truncation.

Site tensors have shape ``(chi_left, 2, chi_right)``.  The state is kept in mixed
canonical form: sites left of ``center`` are left-orthonormal, sites right of it
are right-orthonormal.  This makes the singular values obtained when a two-site
gate is applied the true Schmidt coefficients, so truncation is optimal for the
bond being cut and the discarded weight is an exact local error.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TruncationRecord:
    """Bookkeeping for the accumulated truncation error of a simulation."""

    discarded: list[float] = field(default_factory=list)  # per-gate relative weight lost

    @property
    def total_discarded(self) -> float:
        return float(sum(self.discarded))

    @property
    def fidelity_estimate(self) -> float:
        """Product of (1 - eps_k): the standard lower-bound style estimate of state fidelity."""
        f = 1.0
        for e in self.discarded:
            f *= 1.0 - e
        return f


class MPS:
    """Finite open-boundary matrix product state of ``n`` qubits."""

    def __init__(self, tensors: list[np.ndarray], center: int | None = None):
        self.tensors = [np.asarray(t, dtype=complex) for t in tensors]
        self.center = center
        self.record = TruncationRecord()

    # ------------------------------------------------------------------ builders
    @classmethod
    def product(cls, n: int, bits: str | None = None) -> "MPS":
        """Computational-basis product state (default all zeros)."""
        bits = bits if bits is not None else "0" * n
        if len(bits) != n:
            raise ValueError("bitstring length mismatch")
        ts = []
        for b in bits:
            t = np.zeros((1, 2, 1), dtype=complex)
            t[0, int(b), 0] = 1.0
            ts.append(t)
        return cls(ts, center=0)

    @classmethod
    def from_statevector(cls, vec: np.ndarray, max_bond: int | None = None,
                         cutoff: float = 0.0) -> "MPS":
        """Compress a dense vector by sequential SVDs (TT-SVD)."""
        n = int(np.log2(vec.size))
        if 2**n != vec.size:
            raise ValueError("vector length must be a power of two")
        rest = np.asarray(vec, dtype=complex).reshape(1, -1)
        ts, rec = [], TruncationRecord()
        for _ in range(n - 1):
            chi = rest.shape[0]
            u, s, vh = np.linalg.svd(rest.reshape(chi * 2, -1), full_matrices=False)
            k, err = _truncation_rank(s, max_bond, cutoff)
            rec.discarded.append(err)
            ts.append(u[:, :k].reshape(chi, 2, k))
            rest = s[:k, None] * vh[:k]
        ts.append(rest.reshape(rest.shape[0], 2, 1))
        out = cls(ts, center=n - 1)
        out.record = rec
        return out

    @classmethod
    def random(cls, n: int, chi: int, rng: np.random.Generator) -> "MPS":
        """Random normalised MPS with bond dimension at most ``chi``."""
        dims = [1] + [min(chi, 2 ** min(i, n - i)) for i in range(1, n)] + [1]
        ts = [rng.standard_normal((dims[i], 2, dims[i + 1]))
              + 1j * rng.standard_normal((dims[i], 2, dims[i + 1])) for i in range(n)]
        m = cls(ts, center=None)
        m.canonicalize(0)
        m.normalize()
        return m

    # ----------------------------------------------------------------- properties
    @property
    def n(self) -> int:
        return len(self.tensors)

    def bond_dims(self) -> list[int]:
        """Dimensions of the ``n-1`` internal bonds."""
        return [t.shape[2] for t in self.tensors[:-1]]

    def max_bond_dim(self) -> int:
        return max(self.bond_dims(), default=1)

    def copy(self) -> "MPS":
        m = MPS([t.copy() for t in self.tensors], self.center)
        m.record = TruncationRecord(list(self.record.discarded))
        return m

    # ------------------------------------------------------------ canonical form
    def canonicalize(self, k: int = 0) -> None:
        """Bring the whole chain to mixed canonical form with centre ``k``."""
        if self.center is None:
            for i in range(self.n - 1):
                self._shift_right(i)
            self.center = self.n - 1
        self.move_center(k)

    def _shift_right(self, i: int) -> None:
        l, d, r = self.tensors[i].shape
        q, rr = np.linalg.qr(self.tensors[i].reshape(l * d, r))
        self.tensors[i] = q.reshape(l, d, q.shape[1])
        self.tensors[i + 1] = np.tensordot(rr, self.tensors[i + 1], axes=(1, 0))

    def _shift_left(self, i: int) -> None:
        l, d, r = self.tensors[i].shape
        q, rr = np.linalg.qr(self.tensors[i].reshape(l, d * r).conj().T)
        self.tensors[i] = q.conj().T.reshape(q.shape[1], d, r)
        self.tensors[i - 1] = np.tensordot(self.tensors[i - 1], rr.conj().T, axes=(2, 0))

    def move_center(self, k: int) -> None:
        """Move the orthogonality centre to site ``k`` using QR sweeps."""
        if not 0 <= k < self.n:
            raise IndexError("site out of range")
        if self.center is None:
            self.canonicalize(k)
            return
        while self.center < k:
            self._shift_right(self.center)
            self.center += 1
        while self.center > k:
            self._shift_left(self.center)
            self.center -= 1

    def norm(self) -> float:
        """2-norm of the state."""
        if self.center is None:
            return float(np.sqrt(abs(self.overlap(self))))
        return float(np.linalg.norm(self.tensors[self.center]))

    def normalize(self) -> None:
        nrm = self.norm()
        if self.center is None:
            self.canonicalize(0)
        self.tensors[self.center] /= nrm

    def is_canonical(self, tol: float = 1e-10) -> bool:
        """Verify left/right orthonormality around the centre."""
        c = self.center
        if c is None:
            return False
        for i, t in enumerate(self.tensors):
            l, d, r = t.shape
            if i < c:
                m = t.reshape(l * d, r)
                if not np.allclose(m.conj().T @ m, np.eye(r), atol=tol):
                    return False
            elif i > c:
                m = t.reshape(l, d * r)
                if not np.allclose(m @ m.conj().T, np.eye(l), atol=tol):
                    return False
        return True

    # --------------------------------------------------------------------- gates
    def apply1(self, gate: np.ndarray, i: int) -> None:
        """Apply a single-qubit gate to site ``i`` (exact, no truncation)."""
        # A unitary on the physical leg preserves left/right orthonormality of any site,
        # so the canonical form (and the centre position) survive.
        self.tensors[i] = np.einsum("pa,lar->lpr", gate, self.tensors[i])

    def apply2(self, gate: np.ndarray, i: int, max_bond: int | None = None,
               cutoff: float = 0.0) -> float:
        """Apply a two-qubit gate to adjacent sites ``(i, i+1)`` and truncate.

        Returns the discarded relative weight for this gate.
        """
        if not 0 <= i < self.n - 1:
            raise IndexError("bond out of range")
        self.canonicalize(i) if self.center is None else self.move_center(i)
        a, b = self.tensors[i], self.tensors[i + 1]
        theta = np.einsum("lax,xbr->labr", a, b)
        theta = np.einsum("pqab,labr->lpqr", gate, theta)
        l, _, _, r = theta.shape
        u, s, vh = np.linalg.svd(theta.reshape(l * 2, 2 * r), full_matrices=False)
        k, err = _truncation_rank(s, max_bond, cutoff)
        kept = s[:k]
        total = np.linalg.norm(s)
        kept = kept * (total / np.linalg.norm(kept))  # restore the pre-truncation norm
        self.tensors[i] = u[:, :k].reshape(l, 2, k)
        self.tensors[i + 1] = (kept[:, None] * vh[:k]).reshape(k, 2, r)
        self.center = i + 1
        self.record.discarded.append(err)
        return err

    # ------------------------------------------------------------- contractions
    def overlap(self, other: "MPS") -> complex:
        """<self|other> by left-to-right transfer contraction."""
        if self.n != other.n:
            raise ValueError("size mismatch")
        env = np.ones((1, 1), dtype=complex)
        for a, b in zip(self.tensors, other.tensors):
            env = np.einsum("xy,xas,yat->st", env, a.conj(), b)
        return complex(env[0, 0])

    def expectation(self, ops: dict[int, np.ndarray]) -> complex:
        """<psi| prod_i O_i |psi> / <psi|psi> for single-site operators."""
        env = np.ones((1, 1), dtype=complex)
        for i, t in enumerate(self.tensors):
            o = ops.get(i)
            bt = t if o is None else np.einsum("pa,lar->lpr", o, t)
            env = np.einsum("xy,xas,yat->st", env, t.conj(), bt)
        nrm = np.sqrt(abs(self.overlap(self)))
        return complex(env[0, 0] / nrm**2)

    def amplitude(self, bits: str) -> complex:
        """<bits|psi>."""
        v = np.ones((1,), dtype=complex)
        for t, b in zip(self.tensors, bits):
            v = v @ t[:, int(b), :]
        return complex(v[0])

    def to_statevector(self) -> np.ndarray:
        """Contract to a dense vector (only for small ``n``)."""
        if self.n > 24:
            raise ValueError("refusing to build a dense vector for n > 24")
        v = self.tensors[0]
        for t in self.tensors[1:]:
            v = np.tensordot(v, t, axes=(v.ndim - 1, 0))
        return v.reshape(-1)

    # ------------------------------------------------------------- entanglement
    def schmidt_values(self, cut: int) -> np.ndarray:
        """Normalised Schmidt coefficients across the bond with ``cut`` sites on the left."""
        if not 1 <= cut <= self.n - 1:
            raise IndexError("cut out of range")
        work = self.copy()
        work.move_center(cut - 1)
        t = work.tensors[cut - 1]
        s = np.linalg.svd(t.reshape(-1, t.shape[2]), compute_uv=False)
        return s / np.linalg.norm(s)

    def entropy(self, cut: int) -> float:
        """Von Neumann entanglement entropy (nats) across ``cut``."""
        p = self.schmidt_values(cut) ** 2
        p = p[p > 1e-15]
        return float(-np.sum(p * np.log(p)))

    def entropies(self) -> list[float]:
        """Entanglement entropy across every bond."""
        return [self.entropy(c) for c in range(1, self.n)]

    # ------------------------------------------------------------------ sampling
    def sample(self, shots: int, rng: np.random.Generator) -> list[str]:
        """Draw exact computational-basis samples by sequential conditional sampling."""
        work = self.copy()
        work.canonicalize(0)
        work.normalize()
        out = []
        for _ in range(shots):
            vec = np.ones((1,), dtype=complex)
            bits = []
            for t in work.tensors:
                m0, m1 = vec @ t[:, 0, :], vec @ t[:, 1, :]
                p0, p1 = np.linalg.norm(m0) ** 2, np.linalg.norm(m1) ** 2
                b = int(rng.random() * (p0 + p1) >= p0)
                bits.append(str(b))
                vec = (m0, m1)[b]
                vec = vec / np.linalg.norm(vec)
            out.append("".join(bits))
        return out


def _truncation_rank(s: np.ndarray, max_bond: int | None, cutoff: float) -> tuple[int, float]:
    """Number of singular values to keep and the relative discarded weight."""
    k = len(s)
    if cutoff > 0:
        k = max(1, int(np.sum(s > cutoff * s[0])))
    if max_bond is not None:
        k = min(k, max_bond)
    w = s**2
    tot = w.sum()
    err = float(w[k:].sum() / tot) if tot > 0 else 0.0
    return k, err
