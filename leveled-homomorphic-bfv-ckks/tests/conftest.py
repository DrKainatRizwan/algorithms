import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from leveled_he import BFV, CKKS


@pytest.fixture(scope="session")
def bfv() -> BFV:
    scheme = BFV(n=256, t=7681, levels=4, seed=1)
    scheme.make_galois_keys([1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64], swap=True)
    return scheme


@pytest.fixture(scope="session")
def ckks() -> CKKS:
    scheme = CKKS(n=256, depth=4, seed=2)
    scheme.make_galois_keys([1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64],
                            conjugation=True)
    return scheme
