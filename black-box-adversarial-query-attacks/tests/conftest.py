import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blackbox_attacks import MLP, make_dataset, select_correct  # noqa: E402


@pytest.fixture(scope="session")
def victim():
    """A trained classifier and a few correctly classified test images."""
    x, y = make_dataset(2000, seed=1)
    model = MLP((144, 64, 5), seed=0).fit(x, y, epochs=8)
    xt, yt = make_dataset(400, seed=2)
    cx, cy = select_correct(model, xt, yt, 8)
    return model, cx, cy, xt, yt
