# DCF Monte Carlo Engine

A discounted cash flow (DCF) valuation engine that returns a range of share prices instead
of a single number. It varies revenue growth, EBIT margin, WACC and terminal growth across
thousands of correlated trials.

> **For education only.** This project is not financial advice, and its output is not a
> recommendation to buy or sell any security.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1 | Valuation core: DCF, distributions, correlated simulation, sensitivity | Done |
| 2 | SEC EDGAR data, SQLite cache and FastAPI service | Next |
| 3 | Next.js dashboard | Planned |
| 4 | Public demo | Planned |

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or later.

```bash
cd backend
uv sync
uv run pytest --cov
```

```python
from dcf_engine.core import Company, DriverDistributions, Normal, Pert, Triangular, simulate

company = Company(  # money and shares in millions
    base_revenue=1000,
    net_debt=200,
    diluted_shares=100,
    tax_rate=0.21,
    sales_to_capital=2.5,
    terminal_roic=0.12,
)
distributions = DriverDistributions(
    revenue_growth=Normal(0.08, 0.03),
    ebit_margin=Triangular(0.15, 0.22, 0.28),
    wacc=Pert(0.07, 0.09, 0.12),
    terminal_growth=Pert(0.01, 0.025, 0.04),
)
correlation = [  # same order as the distributions
    [1.0, 0.3, 0.1, 0.2],
    [0.3, 1.0, 0.0, 0.0],
    [0.1, 0.0, 1.0, 0.3],
    [0.2, 0.0, 0.3, 1.0],
]

result = simulate(company, distributions, correlation, horizon=10, n_trials=10_000, seed=42)
p10, p50, p90 = result.percentiles()
print(f"P10 ${p10:.2f}, P50 ${p50:.2f}, P90 ${p90:.2f}")
print(f"{result.share_above(20):.0%} of trials are above a $20 market price")
```

## How it works

[docs/methodology.md](docs/methodology.md) covers the model, the sampling method and the
limitations. The model is tested against a [formula-based spreadsheet](backend/tests/fixtures/dcf_check.xlsx)
and a separately written plain Python version. To time the simulation on your machine, run
`uv run python -m benchmarks.simulation` from `backend/`.

## License

[MIT](LICENSE)
