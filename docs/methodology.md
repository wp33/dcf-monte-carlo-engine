# Methodology

The engine values a company as the present value of its future free cash flow to the
firm, then varies the four most influential assumptions to show a range of outcomes.

## Deterministic model

For each forecast year `t` of `N` (5 or 10):

| Item | Definition |
| --- | --- |
| Growth | Moves in a straight line from the revenue growth input in year 1 to terminal growth in year `N` |
| EBIT | Revenue × EBIT margin |
| Tax | EBIT × tax rate, or 0 when EBIT is negative |
| Reinvestment | Change in revenue ÷ sales-to-capital ratio |
| Free cash flow | EBIT − tax − reinvestment |
| Discount factor | 1 ÷ (1 + WACC)^t, with cash flows at year end |

Reinvestment stands for capital expenditure plus the change in working capital, net of
depreciation. When revenue shrinks it is negative, meaning capital is released.

The terminal value uses Gordon growth, where `g` is terminal growth and NOPAT is EBIT
after tax:

```text
terminal value = NOPAT(N) × (1 + g) × (1 − g ÷ ROIC) ÷ (WACC − g)
```

The `1 − g ÷ ROIC` term charges for growth. When terminal ROIC equals WACC, growth adds no
value. The price per share is (enterprise value − net debt) ÷ diluted shares, floored at 0.

## Simulation

1. Draw correlated standard normals using a factor of the correlation matrix.
2. Convert each to a uniform with the normal CDF (a Gaussian copula).
3. Convert each uniform to a driver value with that driver's inverse CDF: Normal,
   Triangular or PERT.
4. Value every trial with the model above.

This keeps each distribution's exact shape. The correlation inputs apply to the normals in
step 1, so correlations measured on the final drivers can differ slightly.

**Invalid trials.** A trial is redrawn as a whole when WACC exceeds terminal growth by less
than 1 percentage point, or when it breaks another model rule, such as terminal growth
reaching terminal ROIC. The result reports the share of draws discarded. Above 5% the run is
refused, because redrawing that much would noticeably change the distributions you asked for.

**The median differs from the base case.** The base case uses each driver's most likely
value. Skewed inputs and the division by `WACC − g` mean that the median trial will usually
land somewhere else.

## Limitations

- Losses are not carried forward to reduce later taxes.
- Margin, WACC and the tax rate stay constant through the forecast within a trial.
- Net debt is the only claim deducted. Preferred stock, minority interests, leases and
  unexercised options need to be included in the inputs.
- Banks, insurers and REITs are not a good fit for this type of cash flow model.
