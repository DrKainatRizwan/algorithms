"""Monte-Carlo frame/bit error-rate estimation over AWGN and BEC channels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channels import awgn_channel, bec_channel, ebn0_to_sigma
from .code import PolarCode


@dataclass
class ErrorStats:
    """Aggregated error counts of a simulation point."""

    frames: int
    frame_errors: int
    bit_errors: int
    bits: int

    @property
    def fer(self) -> float:
        return self.frame_errors / self.frames

    @property
    def ber(self) -> float:
        return self.bit_errors / self.bits


def simulate_awgn(code: PolarCode, ebn0_db: float, frames: int, list_size: int = 1,
                  seed: int = 0, exact: bool = False) -> ErrorStats:
    """Estimate FER/BER at ``ebn0_db`` with a deterministic random stream."""
    rng = np.random.default_rng(seed)
    sigma = ebn0_to_sigma(ebn0_db, code.rate)
    fe = be = 0
    for _ in range(frames):
        msg = rng.integers(0, 2, code.k, dtype=np.uint8)
        llr = awgn_channel(code.encode(msg), sigma, rng)
        dec = code.decode(llr, list_size=list_size, exact=exact)
        errs = int(np.count_nonzero(dec != msg))
        fe += errs > 0
        be += errs
    return ErrorStats(frames, fe, be, frames * code.k)


def simulate_bec(code: PolarCode, eps: float, frames: int, list_size: int = 1,
                 seed: int = 0) -> ErrorStats:
    """Estimate FER/BER over a BEC(eps)."""
    rng = np.random.default_rng(seed)
    fe = be = 0
    for _ in range(frames):
        msg = rng.integers(0, 2, code.k, dtype=np.uint8)
        llr = bec_channel(code.encode(msg), eps, rng)
        dec = code.decode(llr, list_size=list_size)
        errs = int(np.count_nonzero(dec != msg))
        fe += errs > 0
        be += errs
    return ErrorStats(frames, fe, be, frames * code.k)
