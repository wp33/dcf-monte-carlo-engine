"""One-at-a-time sensitivity, the data behind a tornado chart."""

from dataclasses import dataclass, fields, replace

import numpy as np

from dcf_engine.core.dcf import Company, value_dcf
from dcf_engine.core.simulation import DriverDistributions


@dataclass(frozen=True, slots=True)
class TornadoBar:
    driver: str
    low_input: float
    high_input: float
    price_at_low: float
    price_at_high: float

    @property
    def swing(self) -> float:
        return abs(self.price_at_high - self.price_at_low)


def tornado(
    company: Company,
    distributions: DriverDistributions,
    *,
    horizon: int = 10,
    quantiles: tuple[float, float] = (0.1, 0.9),
) -> list[TornadoBar]:
    """Move each driver to its low and high quantile with the others at their base case.

    Bars are sorted with the largest price swing first.
    """
    if not 0 < quantiles[0] < quantiles[1] < 1:
        raise ValueError("quantiles must be increasing and strictly between 0 and 1")
    base = distributions.base_case()
    bars = []
    for field, dist in zip(fields(base), distributions.as_tuple(), strict=True):
        low, high = (float(x) for x in dist.ppf(np.array(quantiles)))
        try:
            price_low, price_high = (
                value_dcf(company, replace(base, **{field.name: x}), horizon).price_per_share
                for x in (low, high)
            )
        except ValueError as error:
            raise ValueError(f"cannot flex {field.name}: {error}") from error
        bars.append(TornadoBar(field.name, low, high, price_low, price_high))
    return sorted(bars, key=lambda bar: bar.swing, reverse=True)
