import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from delay_proofs import ClassGroup, RSAGroup  # noqa: E402


@pytest.fixture(scope="session")
def rsa():
    return RSAGroup.generate(256, random.Random(1))


@pytest.fixture(scope="session")
def classgroup():
    return ClassGroup.from_seed(b"tests", bits=192)
