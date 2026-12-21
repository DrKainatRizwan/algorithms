"""Geometry of the rotated surface code.

Data qubits sit on a ``d x d`` grid and are numbered row by row.  Plaquette
``(i, j)`` with ``0 <= i, j <= d`` touches the (up to four) data qubits around
the corner ``(i, j)``.  Plaquettes with ``i + j`` even measure Z-parities, the
others X-parities.  Weight-two Z checks live on the left and right edges and
weight-two X checks on the top and bottom edges.
"""

from __future__ import annotations

import numpy as np


class RotatedSurfaceCode:
    """The ``[[d^2, 1, d]]`` rotated surface code for odd distance ``d``."""

    def __init__(self, distance: int) -> None:
        if distance < 3 or distance % 2 == 0:
            raise ValueError("distance must be an odd integer >= 3")
        self.distance = distance
        self.n_qubits = distance * distance
        self.z_checks: list[tuple[int, ...]] = []
        self.x_checks: list[tuple[int, ...]] = []
        for i in range(distance + 1):
            for j in range(distance + 1):
                self._add_plaquette(i, j)
        self.hz = self._matrix(self.z_checks)
        self.hx = self._matrix(self.x_checks)
        # Logical Z is the top row, logical X the left column.
        self.logical_z = np.zeros(self.n_qubits, dtype=np.uint8)
        self.logical_z[:distance] = 1
        self.logical_x = np.zeros(self.n_qubits, dtype=np.uint8)
        self.logical_x[::distance] = 1

    def _add_plaquette(self, i: int, j: int) -> None:
        d = self.distance
        support = tuple(
            r * d + c
            for r in (i - 1, i)
            for c in (j - 1, j)
            if 0 <= r < d and 0 <= c < d
        )
        is_z = (i + j) % 2 == 0
        if len(support) == 4:
            (self.z_checks if is_z else self.x_checks).append(support)
        elif len(support) == 2:
            on_side = j in (0, d)
            if on_side and is_z:
                self.z_checks.append(support)
            elif not on_side and not is_z:
                self.x_checks.append(support)

    def _matrix(self, checks: list[tuple[int, ...]]) -> np.ndarray:
        h = np.zeros((len(checks), self.n_qubits), dtype=np.uint8)
        for row, support in enumerate(checks):
            h[row, list(support)] = 1
        return h

    def syndrome(self, x_error: np.ndarray) -> np.ndarray:
        """Z-check outcomes produced by a pattern of bit flips."""
        return (self.hz @ x_error.astype(np.int64)) % 2

    def is_logical_flip(self, x_residual: np.ndarray) -> bool:
        """Whether a syndrome-free bit-flip pattern anticommutes with logical Z."""
        return bool(int(self.logical_z @ x_residual.astype(np.int64)) % 2)
