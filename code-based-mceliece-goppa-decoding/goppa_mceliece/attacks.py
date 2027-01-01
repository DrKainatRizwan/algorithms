"""Why textbook McEliece needs a CCA transform: three practical attacks."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .goppa import DecodingFailure
from .linalg import matmul, rref
from .schemes import McEliece


def maul(scheme_public_key: np.ndarray, ciphertext: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Turn an encryption of ``m`` into one of ``m + delta`` without the key."""
    return ciphertext ^ matmul(delta, scheme_public_key)


def decryption_oracle(scheme: McEliece) -> Callable[[np.ndarray], bool]:
    """An oracle leaking only whether decryption succeeded."""

    def oracle(ciphertext: np.ndarray) -> bool:
        try:
            scheme.decrypt(ciphertext)
        except DecodingFailure:
            return False
        return True

    return oracle


def reaction_attack(
    ciphertext: np.ndarray, oracle: Callable[[np.ndarray], bool]
) -> np.ndarray:
    """Recover the error vector with ``n`` success/failure queries.

    Flipping an erroneous bit lowers the weight to ``t - 1`` (accepted);
    flipping a clean bit raises it to ``t + 1`` (rejected, except with small
    probability when the word falls near another codeword).
    """
    error = np.zeros(len(ciphertext), dtype=np.uint8)
    for i in range(len(ciphertext)):
        probe = ciphertext.copy()
        probe[i] ^= 1
        error[i] = oracle(probe)
    return error


def solve_message(public_key: np.ndarray, word: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Solve ``m G' = word`` on an information set chosen following ``order``."""
    k = public_key.shape[0]
    _, pivots = rref(public_key, order)
    augmented = np.concatenate([public_key[:, pivots].T, word[pivots][:, None]], axis=1)
    reduced, _ = rref(augmented, range(k))
    return reduced[:k, k]


def message_resend_attack(
    public_key: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    t: int,
    rng: np.random.Generator,
    max_iterations: int = 5_000,
) -> tuple[np.ndarray, int] | None:
    """Recover a message that was encrypted twice (Berson, 1997).

    Positions where the ciphertexts agree are almost surely error free, so the
    information set is drawn from them. Returns ``(message, iterations)``.
    """
    differ = first ^ second
    clean = np.flatnonzero(differ == 0)
    dirty = np.flatnonzero(differ)
    for iteration in range(1, max_iterations + 1):
        order = np.concatenate([rng.permutation(clean), rng.permutation(dirty)])
        message = solve_message(public_key, first, order)
        if int((matmul(message, public_key) ^ first).sum()) == t:
            return message, iteration
    return None
