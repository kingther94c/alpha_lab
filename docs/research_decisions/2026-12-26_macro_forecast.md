# Research decision record — forecasting asset returns with macro indicators

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `macro-forecast`                                                   |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject` for monthly timing of single asset classes; the framework itself stays in use |
| **Notebook**     | `notebooks/10_strategy_research/24_macro_forecast_framework.ipynb` |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Which macro indicators predict next month's return of the major asset classes, and do forecasts from them make a better timing strategy, alone or on top of price trend?

## 2. Hypothesis & economic rationale

Risk premia should move with the business cycle, policy, inflation and valuation. The reason for each of the 14 indicators is in `data.macro_indicators.INDICATORS`. Rules were committed before the
first run (`f653db8`).

## 3. Universe & data

- Ten series, one per asset class and region: US, European, Japanese and emerging stocks, two Treasury maturities, two credit grades, gold, commodities. 1975–2022.
- Indicators as known at the time: yields a day late, CPI and unemployment (not seasonally adjusted) from the 25th of the next month, sentiment, oil and dollar a month late, Shiller earnings six
  months late. Revised series (industrial production, payrolls, permits, financial-conditions indices) are excluded.
- **Holdout 2023-01-01 → 2026-11-30: not opened.**

## 4. Signal & portfolio construction

Regressions renewed monthly on past data, at least ten years. Models: average of one-indicator forecasts, or ridge on all. Weights grow with the forecast, long only, financed at the T-bill rate.

## 5. Headline performance

| 1987–2022 | Sharpe over cash | against `average` | t | out-of-sample R² |
|---|---|---|---|---|
| average return so far (no prediction) | 0.44 | | | |
| trend | 0.47 | +0.03 | 0.5 | −0.3% |
| macro | 0.47 | +0.03 | 0.7 | −0.1% |
| trend + macro | 0.48 | +0.04 | 0.8 | −0.1% |
| ridge | 0.52 | +0.08 | 1.3 | −1.9% |
| *80/20* | *0.55* | | | |

## 6. Diagnostics

Scan: 7 of 140 indicator–asset pairs with p < 5%, 7 expected by chance; with time-shifted indicators the median is 4 and the 95th percentile 11. None passes a 10% false-discovery rate.

## 7. Robustness

Nine neighbouring settings per model give +0.01 to +0.10 against `average`. A 12-month horizon finds no more.

## 8. Failure modes

Low power for weak effects: a true R² of 1% is found in 47% of simulated cases for a single test and in 4% after correcting for 140. The relation between macro and returns may also change over
time, which an expanding regression averages away.

## 9. Decision

**`reject`** macro indicators as monthly return forecasts for single asset classes. Do not add indicators to this universe until one passes.

**Keep the framework:** universe, indicators, forecast and weights can each be replaced, and tests check that no later data is used.

**The timing strategy of notebook 22** is not affected: it holds or leaves an asset by a fixed trend rule and spreads over 12 assets, and it still waits for its holdout.

## 10. Next steps

- More breadth: the same framework on *relative* returns across the 49 US industries of the Kenneth French library (daily since 1926), with price signals and each industry's sensitivity to
  the macro indicators. Many assets a month give far more evidence than ten.

## 11. Appendix / supporting artifacts

- Code: `data/macro_indicators.py`, `ml/return_forecast.py`, `ml.evaluate.clark_west`, `ml.cv.ExpandingSplit`. Tests: `tests/test_return_forecast.py`.
