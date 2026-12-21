"""Deterministic discounted cash flow model.

Free cash flow to the firm is projected for 5 or 10 years, a Gordon growth terminal
value is added, and net debt is deducted to reach a value per share. The simulation
runs the same year-by-year projection on arrays, so both share one implementation.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

SUPPORTED_HORIZONS = (5, 10)
MIN_SPREAD = 0.01
"""Smallest allowed gap between WACC and terminal growth."""

_SPREAD_TOLERANCE = 1e-12  # so that 0.04 - 0.03 counts as a one-point spread


def require_finite(obj: object) -> None:
    """Reject NaN and infinity in any field of a dataclass of floats."""
    for field in fields(obj):  # type: ignore[arg-type]
        if not math.isfinite(getattr(obj, field.name)):
            raise ValueError(f"{field.name} must be a finite number")


@dataclass(frozen=True, slots=True)
class Company:
    """Facts and fixed assumptions that do not vary between trials.

    Money and share counts can use any scale as long as it is the same one
    (for example, both in millions).
    """

    base_revenue: float
    """Revenue in the most recent fiscal year."""
    net_debt: float
    """Debt minus cash. Negative when the company holds net cash."""
    diluted_shares: float
    tax_rate: float
    sales_to_capital: float
    """Revenue added per unit of capital reinvested during the forecast."""
    terminal_roic: float
    """Return on new invested capital after the forecast ends."""

    def __post_init__(self) -> None:
        require_finite(self)
        for name in ("base_revenue", "diluted_shares", "sales_to_capital", "terminal_roic"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than 0")
        if not 0 <= self.tax_rate < 1:
            raise ValueError("tax_rate must be at least 0 and less than 1")


@dataclass(frozen=True, slots=True)
class Drivers:
    """The four assumptions that the simulation varies. All are decimals (0.08 = 8%)."""

    revenue_growth: float
    """Growth in year 1. It fades in a straight line to terminal growth by the final year."""
    ebit_margin: float
    wacc: float
    terminal_growth: float

    def __post_init__(self) -> None:
        require_finite(self)


@dataclass(frozen=True, slots=True)
class YearFlow:
    """One forecast year. Each field holds one value per trial."""

    revenue: FloatArray
    ebit: FloatArray
    tax: FloatArray
    reinvestment: FloatArray
    fcff: FloatArray
    discount_factor: FloatArray


@dataclass(frozen=True, slots=True)
class DCFResult:
    """A single valuation with its yearly detail. Yearly arrays start at forecast year 1."""

    revenue: FloatArray
    ebit: FloatArray
    tax: FloatArray
    reinvestment: FloatArray
    fcff: FloatArray
    discount_factor: FloatArray
    terminal_value: float
    """Value at the end of the forecast, before discounting."""
    pv_terminal_value: float
    enterprise_value: float
    equity_value: float
    """Enterprise value minus net debt. Can be negative."""
    price_per_share: float
    """Equity value per share, floored at 0 because shareholders have limited liability."""


def check_horizon(horizon: int) -> None:
    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(f"horizon must be one of {SUPPORTED_HORIZONS}, got {horizon}")


def valid_trials(company: Company, drivers: FloatArray) -> NDArray[np.bool_]:
    """Mark the rows of ``drivers`` (one column per driver) that the model can value."""
    growth, margin, wacc, terminal_growth = drivers.T
    return np.asarray(
        (growth > -1)
        & (margin <= 1)
        & (wacc > 0)
        & (terminal_growth > -1)
        & (wacc - terminal_growth >= MIN_SPREAD - _SPREAD_TOLERANCE)
        & (terminal_growth < company.terminal_roic)
    )


def check_drivers(company: Company, drivers: Drivers) -> None:
    """Raise a specific error for the first rule that a single set of drivers breaks."""
    if drivers.revenue_growth <= -1:
        raise ValueError("revenue_growth must be greater than -100%")
    if drivers.ebit_margin > 1:
        raise ValueError("ebit_margin cannot exceed 100%")
    if drivers.wacc <= 0:
        raise ValueError("wacc must be greater than 0")
    if drivers.terminal_growth <= -1:
        raise ValueError("terminal_growth must be greater than -100%")
    if drivers.wacc - drivers.terminal_growth < MIN_SPREAD - _SPREAD_TOLERANCE:
        raise ValueError(
            f"wacc ({drivers.wacc:.2%}) must exceed terminal_growth "
            f"({drivers.terminal_growth:.2%}) by at least {MIN_SPREAD:.0%}"
        )
    if drivers.terminal_growth >= company.terminal_roic:
        raise ValueError("terminal_growth must be less than terminal_roic")


def project(company: Company, drivers: FloatArray, horizon: int) -> Iterator[YearFlow]:
    """Yield the forecast one year at a time for every row of ``drivers``.

    Working year by year keeps memory proportional to the number of trials.
    """
    growth, margin, wacc, terminal_growth = drivers.T
    revenue = np.full(len(drivers), company.base_revenue)
    discount_factor = np.ones(len(drivers))
    for year in range(horizon):
        fade = year / (horizon - 1)
        next_revenue = revenue * (1 + growth + (terminal_growth - growth) * fade)
        ebit = next_revenue * margin
        tax = np.maximum(ebit, 0) * company.tax_rate
        reinvestment = (next_revenue - revenue) / company.sales_to_capital
        discount_factor = discount_factor / (1 + wacc)
        revenue = next_revenue
        yield YearFlow(
            revenue=revenue,
            ebit=ebit,
            tax=tax,
            reinvestment=reinvestment,
            fcff=ebit - tax - reinvestment,
            discount_factor=discount_factor,
        )


def terminal_value(company: Company, drivers: FloatArray, final_year: YearFlow) -> FloatArray:
    """Gordon growth value at the end of the forecast.

    The share of profit reinvested is growth / ROIC, so faster terminal growth
    always costs more reinvestment.
    """
    _, _, wacc, growth = drivers.T
    next_nopat = (final_year.ebit - final_year.tax) * (1 + growth)
    return np.asarray(next_nopat * (1 - growth / company.terminal_roic) / (wacc - growth))


def enterprise_value(company: Company, drivers: FloatArray, horizon: int) -> FloatArray:
    """Present value of the forecast and terminal value for every row of ``drivers``."""
    total = np.zeros(len(drivers))
    for year in project(company, drivers, horizon):
        total += year.fcff * year.discount_factor
    total += terminal_value(company, drivers, year) * year.discount_factor
    return total


def value_dcf(company: Company, drivers: Drivers, horizon: int = 10) -> DCFResult:
    """Value a company from one set of assumptions."""
    check_horizon(horizon)
    check_drivers(company, drivers)
    row = np.array(
        [[drivers.revenue_growth, drivers.ebit_margin, drivers.wacc, drivers.terminal_growth]]
    )
    years = list(project(company, row, horizon))

    def column(name: str) -> FloatArray:
        return np.concatenate([getattr(year, name) for year in years])

    fcff, discount_factor = column("fcff"), column("discount_factor")
    tv = float(terminal_value(company, row, years[-1])[0])
    pv_tv = tv * float(discount_factor[-1])
    ev = float(fcff @ discount_factor) + pv_tv
    equity_value = ev - company.net_debt
    return DCFResult(
        revenue=column("revenue"),
        ebit=column("ebit"),
        tax=column("tax"),
        reinvestment=column("reinvestment"),
        fcff=fcff,
        discount_factor=discount_factor,
        terminal_value=tv,
        pv_terminal_value=pv_tv,
        enterprise_value=ev,
        equity_value=equity_value,
        price_per_share=max(equity_value, 0.0) / company.diluted_shares,
    )
