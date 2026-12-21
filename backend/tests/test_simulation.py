from dataclasses import asdict, astuple, replace

import numpy as np
import pytest
from scipy import stats

from benchmarks.naive import naive_price
from dcf_engine.core import (
    Company,
    DriverDistributions,
    Drivers,
    Normal,
    TooManyInvalidTrialsError,
    simulate,
    value_dcf,
)

CORRELATION = [
    [1.0, 0.3, 0.1, 0.2],
    [0.3, 1.0, 0.0, 0.0],
    [0.1, 0.0, 1.0, 0.3],
    [0.2, 0.0, 0.3, 1.0],
]


@pytest.mark.parametrize("horizon", [5, 10])
def test_zero_variance_equals_the_deterministic_model(
    company: Company, drivers: Drivers, horizon: int
) -> None:
    fixed = DriverDistributions(*(Normal(value, 0) for value in astuple(drivers)))
    result = simulate(company, fixed, CORRELATION, horizon=horizon, n_trials=100)
    expected = value_dcf(company, drivers, horizon).price_per_share
    np.testing.assert_allclose(result.prices, expected, rtol=1e-12)


@pytest.mark.parametrize("horizon", [5, 10])
def test_every_trial_matches_the_independent_loop(
    company: Company, distributions: DriverDistributions, horizon: int
) -> None:
    result = simulate(company, distributions, CORRELATION, horizon=horizon, n_trials=500, seed=3)
    expected = [
        naive_price(*row, **asdict(company), horizon=horizon) for row in result.drivers.tolist()
    ]
    np.testing.assert_allclose(result.prices, expected, rtol=1e-9)


def test_same_seed_gives_identical_results(
    company: Company, distributions: DriverDistributions
) -> None:
    first = simulate(company, distributions, CORRELATION)
    again = simulate(company, distributions, CORRELATION, seed=first.seed)
    other = simulate(company, distributions, CORRELATION, seed=first.seed + 1)
    np.testing.assert_array_equal(first.prices, again.prices)
    assert not np.array_equal(first.prices, other.prices)


def test_drivers_keep_their_correlation_and_shape(
    company: Company, distributions: DriverDistributions
) -> None:
    drivers = simulate(company, distributions, CORRELATION, n_trials=100_000, seed=1).drivers
    # A Gaussian copula with correlation r has rank correlation (6 / pi) * asin(r / 2)
    expected = 6 / np.pi * np.arcsin(np.array(CORRELATION) / 2)
    np.testing.assert_allclose(stats.spearmanr(drivers).statistic, expected, atol=0.015)
    levels = np.array([0.1, 0.5, 0.9])
    for column, dist in zip(drivers.T, distributions.as_tuple(), strict=True):
        np.testing.assert_allclose(np.quantile(column, levels), dist.ppf(levels), atol=0.001)


def test_drivers_are_independent_by_default(
    company: Company, distributions: DriverDistributions
) -> None:
    drivers = simulate(company, distributions, n_trials=100_000, seed=1).drivers
    np.testing.assert_allclose(np.corrcoef(drivers.T), np.eye(4), atol=0.015)


def test_invalid_trials_are_redrawn_and_reported(
    company: Company, distributions: DriverDistributions
) -> None:
    # The gap has mean 6 points and standard deviation 2.7, so about 3% of draws break the rule
    risky = replace(distributions, wacc=Normal(0.09, 0.025), terminal_growth=Normal(0.03, 0.01))
    result = simulate(company, risky, n_trials=50_000, seed=1)
    assert len(result.prices) == 50_000
    assert result.redrawn_share == pytest.approx(
        stats.norm.cdf(-0.05 / np.hypot(0.025, 0.01)), abs=0.005
    )
    assert (result.drivers[:, 2] - result.drivers[:, 3]).min() >= 0.01 - 1e-9
    assert np.isfinite(result.prices).all()


def test_refuses_to_run_when_too_many_trials_are_invalid(
    company: Company, distributions: DriverDistributions
) -> None:
    overlapping = replace(distributions, wacc=Normal(0.05, 0.03))
    with pytest.raises(TooManyInvalidTrialsError, match="cannot be valued"):
        simulate(company, overlapping, seed=1)


def test_reports_trials_where_debt_exceeds_value(
    company: Company, distributions: DriverDistributions
) -> None:
    median_value = float(np.median(simulate(company, distributions, seed=1).prices)) * 100 + 200
    result = simulate(replace(company, net_debt=median_value), distributions, seed=1)
    assert result.wiped_out_share == pytest.approx(0.5, abs=0.001)
    assert np.mean(result.prices == 0) == result.wiped_out_share


def test_summary_statistics(company: Company, distributions: DriverDistributions) -> None:
    result = simulate(company, distributions, CORRELATION, seed=1)
    p10, p50, p90 = result.percentiles()
    assert p10 < p50 < p90
    assert result.share_above(p10) == pytest.approx(0.9, abs=0.001)

    histogram = result.histogram(bins=40)
    assert len(histogram.counts) == 40
    assert histogram.counts.sum() + histogram.below + histogram.above == 10_000
    assert histogram.below == histogram.above == 50


@pytest.mark.parametrize("n_trials", [0, 1_000_001])
def test_rejects_unreasonable_trial_counts(
    company: Company, distributions: DriverDistributions, n_trials: int
) -> None:
    with pytest.raises(ValueError, match="n_trials"):
        simulate(company, distributions, n_trials=n_trials)


def test_rejects_unusable_base_case(company: Company, distributions: DriverDistributions) -> None:
    with pytest.raises(ValueError, match="must exceed terminal_growth"):
        simulate(company, replace(distributions, wacc=Normal(0.02, 0)))
