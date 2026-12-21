from dataclasses import replace

import pytest

from dcf_engine.core import Company, DriverDistributions, Drivers, Normal, tornado, value_dcf


def test_bars_flex_one_driver_at_a_time(
    company: Company, drivers: Drivers, distributions: DriverDistributions
) -> None:
    bars = tornado(company, distributions, horizon=5)
    assert {bar.driver for bar in bars} == set(Drivers.__dataclass_fields__)
    for bar in bars:
        for value, price in (
            (bar.low_input, bar.price_at_low),
            (bar.high_input, bar.price_at_high),
        ):
            expected = value_dcf(company, replace(drivers, **{bar.driver: value}), 5)
            assert price == expected.price_per_share


def test_bars_are_sorted_and_point_the_right_way(
    company: Company, distributions: DriverDistributions
) -> None:
    bars = tornado(company, distributions)
    assert [bar.swing for bar in bars] == sorted((bar.swing for bar in bars), reverse=True)
    by_driver = {bar.driver: bar for bar in bars}
    assert by_driver["wacc"].price_at_high < by_driver["wacc"].price_at_low
    assert by_driver["ebit_margin"].price_at_high > by_driver["ebit_margin"].price_at_low


def test_names_the_driver_that_cannot_be_flexed(
    company: Company, distributions: DriverDistributions
) -> None:
    with pytest.raises(ValueError, match="cannot flex wacc"):
        tornado(company, replace(distributions, wacc=Normal(0.09, 0.05)))


@pytest.mark.parametrize("quantiles", [(0.9, 0.1), (0, 0.9), (0.1, 1)])
def test_rejects_bad_quantiles(
    company: Company, distributions: DriverDistributions, quantiles: tuple[float, float]
) -> None:
    with pytest.raises(ValueError, match="quantiles"):
        tornado(company, distributions, quantiles=quantiles)
