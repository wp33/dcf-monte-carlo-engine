"""The DCF model written as a plain Python loop, straight from the definition.

It shares no code with ``dcf_engine``, so tests use it to check the vectorized model
and the benchmark uses it as the baseline to beat.
"""


def naive_price(
    growth: float,
    margin: float,
    wacc: float,
    terminal_growth: float,
    *,
    base_revenue: float,
    net_debt: float,
    diluted_shares: float,
    tax_rate: float,
    sales_to_capital: float,
    terminal_roic: float,
    horizon: int,
) -> float:
    revenue = base_revenue
    enterprise_value = 0.0
    nopat = 0.0
    for year in range(1, horizon + 1):
        year_growth = growth + (terminal_growth - growth) * (year - 1) / (horizon - 1)
        previous, revenue = revenue, revenue * (1 + year_growth)
        ebit = revenue * margin
        nopat = ebit - (ebit * tax_rate if ebit > 0 else 0.0)
        cash_flow = nopat - (revenue - previous) / sales_to_capital
        enterprise_value += cash_flow / (1 + wacc) ** year
    terminal_cash_flow = nopat * (1 + terminal_growth) * (1 - terminal_growth / terminal_roic)
    enterprise_value += terminal_cash_flow / (wacc - terminal_growth) / (1 + wacc) ** horizon
    return max(enterprise_value - net_debt, 0.0) / diluted_shares
