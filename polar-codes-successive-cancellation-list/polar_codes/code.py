"""High-level polar code object tying construction, encoding and decoding together."""
from __future__ import annotations

import numpy as np

from .construction import design_awgn_ga
from .crc import CRC
from .decoders import ListResult, sc_decode, scl_decode
from .transform import log2_int, polar_transform


class PolarCode:
    """A (N, K) polar code, optionally with an outer CRC.

    ``k`` is the number of *message* bits.  With a CRC the information set has
    ``k + crc.degree`` positions, so the overall rate is ``k / n`` unchanged.
    """

    def __init__(self, n: int, k: int, design_ebn0_db: float = 2.0,
                 crc: str | None = None, info_mask: np.ndarray | None = None) -> None:
        log2_int(n)
        self.n, self.k = n, k
        self.crc = CRC(crc) if crc else None
        self.k_total = k + (self.crc.degree if self.crc else 0)
        if info_mask is None:
            info_mask = design_awgn_ga(n, self.k_total, design_ebn0_db)
        info_mask = np.asarray(info_mask, dtype=bool)
        if info_mask.sum() != self.k_total:
            raise ValueError("info mask size must equal k plus CRC length")
        self.info_mask = info_mask
        self.frozen = ~info_mask

    @property
    def rate(self) -> float:
        return self.k / self.n

    def encode(self, message: np.ndarray) -> np.ndarray:
        """Encode ``k`` message bits to an ``n``-bit codeword."""
        message = np.asarray(message, dtype=np.uint8)
        if len(message) != self.k:
            raise ValueError(f"expected {self.k} message bits")
        word = self.crc.append(message) if self.crc else message
        u = np.zeros(self.n, dtype=np.uint8)
        u[self.info_mask] = word
        return polar_transform(u)

    def decode(self, llr: np.ndarray, list_size: int = 1, exact: bool = False) -> np.ndarray:
        """Decode channel LLRs to ``k`` message bits.

        ``list_size == 1`` runs plain SC.  Otherwise SCL runs and, with a CRC,
        the best CRC-valid path is returned (falling back to the best metric).
        """
        if list_size == 1:
            u = sc_decode(llr, self.frozen, exact=exact)
            return u[self.info_mask][: self.k]
        res = scl_decode(llr, self.frozen, list_size=list_size, exact=exact)
        return self.select(res)

    def select(self, res: ListResult) -> np.ndarray:
        """Pick the output message from an SCL result."""
        words = res.u[:, self.info_mask]
        if self.crc is not None:
            for w in words:
                if self.crc.check(w):
                    return w[: self.k]
        return words[0][: self.k]
