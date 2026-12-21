"""Input distributions, each defined by its inverse CDF.

Sampling goes through ``ppf`` rather than a random generator so that correlated
uniforms can be turned into any mix of distribution shapes.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.special import betaincinv, ndtri

from dcf_engine.core.dcf import FloatArray, require_finite


class Distribution(Protocol):
    @property
    def most_likely(self) -> float:
        """The value used for this driver in the base case."""
        ...

    def ppf(self, u: FloatArray) -> FloatArray:
        """Map probabilities strictly between 0 and 1 to values."""
        ...


@dataclass(frozen=True, slots=True)
class Normal:
    mean: float
    std: float

    def __post_init__(self) -> None:
        require_finite(self)
        if self.std < 0:
            raise ValueError("std cannot be negative")

    @property
    def most_likely(self) -> float:
        return self.mean

    def ppf(self, u: FloatArray) -> FloatArray:
        return np.asarray(self.mean + self.std * ndtri(u))


def _check_range(low: float, mode: float, high: float) -> None:
    if not low <= mode <= high:
        raise ValueError(f"expected low <= mode <= high, got {low}, {mode}, {high}")


@dataclass(frozen=True, slots=True)
class Triangular:
    low: float
    mode: float
    high: float

    def __post_init__(self) -> None:
        require_finite(self)
        _check_range(self.low, self.mode, self.high)

    @property
    def most_likely(self) -> float:
        return self.mode

    def ppf(self, u: FloatArray) -> FloatArray:
        width = self.high - self.low
        if width == 0:
            return np.full_like(u, self.mode)
        rising = self.low + np.sqrt(u * width * (self.mode - self.low))
        falling = self.high - np.sqrt((1 - u) * width * (self.high - self.mode))
        return np.where(u * width < self.mode - self.low, rising, falling)


@dataclass(frozen=True, slots=True)
class Pert:
    """A smooth alternative to the triangular distribution, built on the beta distribution."""

    low: float
    mode: float
    high: float
    shape: float = 4.0
    """Weight on the mode. Higher values give a narrower peak; 4 is the usual choice."""

    def __post_init__(self) -> None:
        require_finite(self)
        _check_range(self.low, self.mode, self.high)
        if self.shape < 0:
            raise ValueError("shape cannot be negative")

    @property
    def most_likely(self) -> float:
        return self.mode

    def ppf(self, u: FloatArray) -> FloatArray:
        width = self.high - self.low
        if width == 0:
            return np.full_like(u, self.mode)
        alpha = 1 + self.shape * (self.mode - self.low) / width
        beta = 1 + self.shape * (self.high - self.mode) / width
        return np.asarray(self.low + width * betaincinv(alpha, beta, u))
