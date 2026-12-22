from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from openpyxl import load_workbook

from benchmarks.naive import naive_price
from dcf_engine.core import Company, Drivers, value_dcf

WORKBOOK = Path(__file__).parent / "fixtures" / "dcf_check.xlsx"


@pytest.mark.parametrize("horizon", [5, 10])
def test_matches_spreadsheet(horizon: int) -> None:
    """The workbook does the same valuation with ordinary cell formulas."""
    sheet = load_workbook(WORKBOOK, data_only=True)[f"{horizon}-year"]
    cells = {row[0].value: row[1].value for row in sheet.iter_rows(max_col=2) if row[0].value}
    company = Company(**{name: cells[name] for name in Company.__dataclass_fields__})
    drivers = Drivers(**{name: cells[name] for name in Drivers.__dataclass_fields__})

    result = value_dcf(company, drivers, horizon)

    assert result.enterprise_value == pytest.approx(cells["enterprise_value"], abs=0.005)
    assert result.pv_terminal_value == pytest.approx(cells["pv_terminal_value"], abs=0.005)
    assert result.price_per_share == pytest.approx(cells["price_per_share"], abs=0.005)


@given(
    growth=st.floats(-0.5, 1.0),
    margin=st.floats(-0.5, 0.9),
    terminal_growth=st.floats(-0.05, 0.05),
    spread=st.floats(0.0101, 0.2),
    net_debt=st.floats(-5000, 5000),
    horizon=st.sampled_from([5, 10]),
)
def test_matches_independent_loop(
    growth: float,
    margin: float,
    terminal_growth: float,
    spread: float,
    net_debt: float,
    horizon: int,
) -> None:
    company = Company(
        base_revenue=1000,
        net_debt=net_debt,
        diluted_shares=100,
        tax_rate=0.21,
        sales_to_capital=2.5,
        terminal_roic=0.12,
    )
    drivers = Drivers(growth, margin, max(terminal_growth + spread, 0.001), terminal_growth)
    assume(drivers.wacc - terminal_growth >= 0.01)
    expected = naive_price(**_positional(drivers), **asdict(company), horizon=horizon)
    actual = value_dcf(company, drivers, horizon).price_per_share
    assert actual == pytest.approx(expected, rel=1e-9, abs=1e-6)


def _positional(drivers: Drivers) -> dict[str, float]:
    return {
        "growth": drivers.revenue_growth,
        "margin": drivers.ebit_margin,
        "wacc": drivers.wacc,
        "terminal_growth": drivers.terminal_growth,
    }


@pytest.mark.parametrize("horizon", [5, 10])
def test_zero_growth_is_a_perpetuity(company: Company, horizon: int) -> None:
    result = value_dcf(company, Drivers(0, 0.2, 0.08, 0), horizon)
    assert result.enterprise_value == pytest.approx(1000 * 0.2 * 0.79 / 0.08)


@pytest.mark.parametrize("terminal_growth", [-0.03, 0.0, 0.03])
def test_terminal_growth_adds_no_value_when_roic_equals_wacc(
    company: Company, terminal_growth: float
) -> None:
    company = replace(company, terminal_roic=0.09)
    result = value_dcf(company, Drivers(0.05, 0.2, 0.09, terminal_growth))
    next_nopat = result.ebit[-1] * 0.79 * (1 + terminal_growth)
    assert result.terminal_value == pytest.approx(next_nopat / 0.09)


@pytest.mark.parametrize("horizon", [5, 10])
def test_growth_fades_from_first_year_to_terminal_rate(
    company: Company, drivers: Drivers, horizon: int
) -> None:
    revenue = value_dcf(company, drivers, horizon).revenue
    growth = revenue / np.concatenate([[1000], revenue[:-1]]) - 1
    assert len(revenue) == horizon
    assert growth == pytest.approx(np.linspace(0.08, 0.025, horizon))


def test_losses_are_not_taxed(company: Company) -> None:
    result = value_dcf(company, Drivers(0.05, -0.1, 0.09, 0.02))
    assert (result.ebit < 0).all()
    assert (result.tax == 0).all()


def test_price_floors_at_zero_when_debt_exceeds_value(company: Company, drivers: Drivers) -> None:
    result = value_dcf(replace(company, net_debt=1e6), drivers)
    assert result.equity_value < 0
    assert result.price_per_share == 0


def test_net_cash_adds_value(company: Company, drivers: Drivers) -> None:
    indebted = value_dcf(replace(company, net_debt=0), drivers)
    cash_rich = value_dcf(replace(company, net_debt=-500), drivers)
    assert cash_rich.price_per_share - indebted.price_per_share == pytest.approx(5)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"wacc": 0.025}, "must exceed terminal_growth"),
        ({"wacc": 0.02}, "must exceed terminal_growth"),
        ({"wacc": 0.0349}, "must exceed terminal_growth"),
        ({"wacc": 0.0, "terminal_growth": -0.05}, "wacc must be greater than 0"),
        ({"wacc": 0.3, "terminal_growth": 0.12}, "less than terminal_roic"),
        ({"terminal_growth": -1.0}, "terminal_growth must be greater than -100%"),
        ({"revenue_growth": -1.0}, "revenue_growth must be greater than -100%"),
        ({"ebit_margin": 1.01}, "ebit_margin cannot exceed 100%"),
    ],
)
def test_rejects_unusable_drivers(
    company: Company, drivers: Drivers, change: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        value_dcf(company, replace(drivers, **change))


def test_accepts_exactly_the_minimum_spread(company: Company) -> None:
    # 0.04 - 0.03 is slightly below 0.01 in floating point
    assert value_dcf(company, Drivers(0.05, 0.2, 0.04, 0.03)).price_per_share > 0


@pytest.mark.parametrize(
    "change",
    [
        {"diluted_shares": 0},
        {"base_revenue": 0},
        {"base_revenue": -1},
        {"sales_to_capital": 0},
        {"terminal_roic": 0},
        {"tax_rate": 1},
        {"tax_rate": -0.1},
        {"net_debt": float("nan")},
        {"diluted_shares": float("inf")},
    ],
)
def test_rejects_unusable_company(company: Company, change: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=next(iter(change))):
        replace(company, **change)


def test_rejects_non_finite_drivers() -> None:
    with pytest.raises(ValueError, match="wacc must be a finite number"):
        Drivers(0.05, 0.2, float("nan"), 0.02)


@pytest.mark.parametrize("horizon", [0, 1, 7])
def test_rejects_unsupported_horizon(company: Company, drivers: Drivers, horizon: int) -> None:
    with pytest.raises(ValueError, match="horizon"):
        value_dcf(company, drivers, horizon)
