import pytest

from dcf_engine.core import Company, DriverDistributions, Drivers, Normal, Pert, Triangular


@pytest.fixture
def company() -> Company:
    return Company(
        base_revenue=1000,
        net_debt=200,
        diluted_shares=100,
        tax_rate=0.21,
        sales_to_capital=2.5,
        terminal_roic=0.12,
    )


@pytest.fixture
def drivers() -> Drivers:
    return Drivers(revenue_growth=0.08, ebit_margin=0.22, wacc=0.09, terminal_growth=0.025)


@pytest.fixture
def distributions() -> DriverDistributions:
    """One of each shape, centered on the ``drivers`` fixture."""
    return DriverDistributions(
        revenue_growth=Normal(0.08, 0.03),
        ebit_margin=Triangular(0.15, 0.22, 0.28),
        wacc=Pert(0.07, 0.09, 0.12),
        terminal_growth=Pert(0.01, 0.025, 0.04),
    )
