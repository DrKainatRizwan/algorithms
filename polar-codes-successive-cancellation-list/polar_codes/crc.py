"""Bitwise CRC used to select among list-decoder candidates."""
from __future__ import annotations

import numpy as np

#: Generator polynomials without the leading term, keyed by (name) -> (degree, poly).
CRC_POLYS: dict[str, tuple[int, int]] = {
    "crc8": (8, 0x07),
    "crc11": (11, 0x307),
    "crc16": (16, 0x1021),
}


class CRC:
    """A CRC of ``degree`` bits with the given polynomial (no reflection, zero init)."""

    def __init__(self, name: str = "crc8") -> None:
        if name not in CRC_POLYS:
            raise ValueError(f"unknown CRC {name!r}")
        self.name = name
        self.degree, poly = CRC_POLYS[name]
        self.poly = poly

    def compute(self, bits: np.ndarray) -> np.ndarray:
        """Return the ``degree`` check bits (MSB first) of the message ``bits``."""
        reg = 0
        top = 1 << (self.degree - 1)
        mask = (1 << self.degree) - 1
        for b in np.asarray(bits, dtype=np.uint8):
            feedback = ((reg & top) != 0) ^ bool(b)
            reg = (reg << 1) & mask
            if feedback:
                reg ^= self.poly
        return np.array([(reg >> (self.degree - 1 - i)) & 1 for i in range(self.degree)],
                        dtype=np.uint8)

    def append(self, bits: np.ndarray) -> np.ndarray:
        """Message followed by its check bits."""
        return np.concatenate([np.asarray(bits, dtype=np.uint8), self.compute(bits)])

    def check(self, word: np.ndarray) -> bool:
        """True when ``word`` (message + check bits) has a zero remainder."""
        word = np.asarray(word, dtype=np.uint8)
        return not self.compute(word).any() if len(word) >= self.degree else False
