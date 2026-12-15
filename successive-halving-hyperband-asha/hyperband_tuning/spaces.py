"""Hyperparameter search spaces with sampling and unit-cube encoding."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


class Param:
    """Base class: a one-dimensional hyperparameter domain."""

    def sample(self, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    def to_unit(self, value: Any) -> float:
        """Map a value to [0, 1] (used for distances and diagnostics)."""
        raise NotImplementedError


@dataclass(frozen=True)
class Uniform(Param):
    low: float
    high: float

    def __post_init__(self) -> None:
        if not self.low < self.high:
            raise ValueError("Uniform requires low < high")

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))

    def to_unit(self, value: float) -> float:
        return (value - self.low) / (self.high - self.low)


@dataclass(frozen=True)
class LogUniform(Param):
    low: float
    high: float

    def __post_init__(self) -> None:
        if not 0 < self.low < self.high:
            raise ValueError("LogUniform requires 0 < low < high")

    def sample(self, rng: np.random.Generator) -> float:
        return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))

    def to_unit(self, value: float) -> float:
        return (math.log(value) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))


@dataclass(frozen=True)
class IntUniform(Param):
    low: int
    high: int  # inclusive

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError("IntUniform requires low <= high")

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(self.low, self.high + 1))

    def to_unit(self, value: int) -> float:
        span = self.high - self.low
        return 0.0 if span == 0 else (value - self.low) / span


@dataclass(frozen=True)
class Choice(Param):
    options: Sequence[Any]

    def __post_init__(self) -> None:
        if len(self.options) == 0:
            raise ValueError("Choice needs at least one option")

    def sample(self, rng: np.random.Generator) -> Any:
        return self.options[int(rng.integers(len(self.options)))]

    def to_unit(self, value: Any) -> float:
        idx = list(self.options).index(value)
        return 0.0 if len(self.options) == 1 else idx / (len(self.options) - 1)


@dataclass
class SearchSpace:
    """A named collection of parameters."""

    params: dict[str, Param] = field(default_factory=dict)

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        # Iterate in sorted order so sampling is independent of insertion order.
        return {name: self.params[name].sample(rng) for name in sorted(self.params)}

    def encode(self, config: dict[str, Any]) -> np.ndarray:
        return np.array([self.params[n].to_unit(config[n]) for n in sorted(self.params)])

    def __len__(self) -> int:
        return len(self.params)
