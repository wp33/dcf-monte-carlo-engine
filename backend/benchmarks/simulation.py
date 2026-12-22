"""Compare the vectorized simulation with a plain Python loop over the same trials.

Run with ``uv run python -m benchmarks.simulation``.
"""

import statistics
import time
from collections.abc import Callable
from dataclasses import asdict

import numpy as np

from benchmarks.naive import naive_price
from dcf_engine.core import Company, DriverDistributions, Pert, simulate
from dcf_engine.core.dcf import enterprise_value

COMPANY = Company(
    base_revenue=1000,
    net_debt=200,
    diluted_shares=100,
    tax_rate=0.21,
    sales_to_capital=2.5,
    terminal_roic=0.12,
)
DISTRIBUTIONS = DriverDistributions(
    revenue_growth=Pert(-0.02, 0.08, 0.18),
    ebit_margin=Pert(0.15, 0.22, 0.28),
    wacc=Pert(0.07, 0.09, 0.12),
    terminal_growth=Pert(0.01, 0.025, 0.04),
)
CORRELATION = [
    [1.0, 0.3, 0.1, 0.2],
    [0.3, 1.0, 0.0, 0.0],
    [0.1, 0.0, 1.0, 0.3],
    [0.2, 0.0, 0.3, 1.0],
]


def median_ms(run: Callable[[], object], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def main() -> None:
    print("| Trials | Full simulation | Valuation only, loop | Valuation only, NumPy | Speedup |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for n in (10_000, 100_000):
        sample = simulate(COMPANY, DISTRIBUTIONS, CORRELATION, n_trials=n, seed=1)
        rows = sample.drivers.tolist()
        company = asdict(COMPANY)

        def loop(rows: list[list[float]] = rows, company: dict[str, float] = company) -> None:
            for row in rows:
                naive_price(*row, **company, horizon=10)

        def vectorized(drivers: np.ndarray = sample.drivers) -> None:
            enterprise_value(COMPANY, drivers, 10)

        full = median_ms(
            lambda n=n: simulate(  # type: ignore[misc]
                COMPANY, DISTRIBUTIONS, CORRELATION, n_trials=n, seed=1
            ),
            7,
        )
        slow, fast = median_ms(loop, 3), median_ms(vectorized, 7)
        print(f"| {n:,} | {full:.1f} ms | {slow:.1f} ms | {fast:.2f} ms | {slow / fast:.0f}x |")


if __name__ == "__main__":
    main()
