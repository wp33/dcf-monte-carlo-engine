"""Vectorized Monte Carlo simulation of the DCF model."""

import secrets
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from dcf_engine.core.correlation import correlated_uniforms, correlation_factor
from dcf_engine.core.dcf import (
    Company,
    Drivers,
    FloatArray,
    check_drivers,
    check_horizon,
    enterprise_value,
    valid_trials,
)
from dcf_engine.core.distributions import Distribution

MAX_TRIALS = 1_000_000
MAX_REDRAWN_SHARE = 0.05


class TooManyInvalidTrialsError(ValueError):
    """The distributions produce too many combinations that the model cannot value."""


@dataclass(frozen=True, slots=True)
class DriverDistributions:
    """One distribution per driver. Correlation matrices use this field order."""

    revenue_growth: Distribution
    ebit_margin: Distribution
    wacc: Distribution
    terminal_growth: Distribution

    def as_tuple(self) -> tuple[Distribution, Distribution, Distribution, Distribution]:
        return (self.revenue_growth, self.ebit_margin, self.wacc, self.terminal_growth)

    def base_case(self) -> Drivers:
        return Drivers(*(dist.most_likely for dist in self.as_tuple()))


@dataclass(frozen=True, slots=True)
class Histogram:
    """Trial counts per price bin. The far tails are counted separately to keep bins readable."""

    edges: FloatArray
    counts: np.ndarray[tuple[int], np.dtype[np.int64]]
    below: int
    above: int


@dataclass(frozen=True, slots=True)
class SimulationResult:
    prices: FloatArray
    """Value per share for each trial, floored at 0."""
    drivers: FloatArray
    """The sampled assumptions: one row per trial, columns in ``DriverDistributions`` order."""
    wiped_out_share: float
    """Share of trials where net debt is at least the enterprise value."""
    redrawn_share: float
    """Share of draws discarded because the model could not value them."""
    seed: int
    """Pass this back to ``simulate`` to reproduce the result."""

    def percentiles(self, levels: tuple[float, ...] = (10, 50, 90)) -> tuple[float, ...]:
        return tuple(float(p) for p in np.percentile(self.prices, levels))

    def share_above(self, market_price: float) -> float:
        """Share of trials that value the stock above ``market_price``."""
        return float(np.mean(self.prices > market_price))

    def histogram(self, bins: int = 50, tail: float = 0.5) -> Histogram:
        """Bin the prices, leaving out ``tail`` percent of trials at each end."""
        low, high = np.percentile(self.prices, (tail, 100 - tail))
        counts, edges = np.histogram(self.prices, bins=bins, range=(low, high))
        return Histogram(
            edges=edges,
            counts=counts.astype(np.int64),
            below=int(np.sum(self.prices < edges[0])),
            above=int(np.sum(self.prices > edges[-1])),
        )


def _sample_drivers(
    rng: np.random.Generator,
    company: Company,
    distributions: DriverDistributions,
    factor: FloatArray,
    n_trials: int,
) -> tuple[FloatArray, float]:
    """Draw rows until ``n_trials`` are valid. Returns them with the share discarded."""
    accepted: list[FloatArray] = []
    needed, drawn = n_trials, 0
    while needed:
        uniforms = correlated_uniforms(rng, factor, needed)
        rows = np.column_stack(
            [dist.ppf(uniforms[:, i]) for i, dist in enumerate(distributions.as_tuple())]
        )
        valid = valid_trials(company, rows)
        accepted.append(rows[valid])
        drawn += len(rows)
        needed -= int(valid.sum())
        redrawn_share = (drawn - (n_trials - needed)) / drawn
        if redrawn_share > MAX_REDRAWN_SHARE:
            raise TooManyInvalidTrialsError(
                f"{redrawn_share:.1%} of draws cannot be valued (limit {MAX_REDRAWN_SHARE:.0%}). "
                "Usually WACC and terminal growth overlap: narrow them or move them apart."
            )
    return np.concatenate(accepted), redrawn_share


def simulate(
    company: Company,
    distributions: DriverDistributions,
    correlation: ArrayLike | None = None,
    *,
    horizon: int = 10,
    n_trials: int = 10_000,
    seed: int | None = None,
) -> SimulationResult:
    """Value a company under ``n_trials`` random draws of its drivers.

    ``correlation`` is a 4x4 matrix in ``DriverDistributions`` order; leaving it out
    means the drivers are independent. It applies to the underlying normal draws, so
    correlations measured on the sampled drivers can differ slightly.
    """
    check_horizon(horizon)
    check_drivers(company, distributions.base_case())
    if not 1 <= n_trials <= MAX_TRIALS:
        raise ValueError(f"n_trials must be between 1 and {MAX_TRIALS:,}")
    factor = correlation_factor(np.eye(4) if correlation is None else correlation, size=4)
    if seed is None:
        seed = secrets.randbits(53)  # JavaScript clients can represent this exactly

    rng = np.random.default_rng(seed)
    drivers, redrawn_share = _sample_drivers(rng, company, distributions, factor, n_trials)

    equity_value = enterprise_value(company, drivers, horizon) - company.net_debt

    return SimulationResult(
        prices=np.maximum(equity_value, 0) / company.diluted_shares,
        drivers=drivers,
        wiped_out_share=float(np.mean(equity_value <= 0)),
        redrawn_share=redrawn_share,
        seed=seed,
    )
