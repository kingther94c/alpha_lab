# Research decision record — which industry will beat the others, with beta taken out

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `industry-relative`                                                |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject` (was `needs_revision`; changed the same day after the ETF test) |
| **Superseded by**| [`industry-etf-momentum`](2026-12-26_industry_etf_momentum.md) |
| **Notebook**     | `notebooks/10_strategy_research/25_industry_relative_forecast.ipynb` |

> **Correction.** The momentum result from 1998 rests on 1998–2000, which gave 54% of it. From 2001 the Sharpe ratio is 0.23 (t 1.1) on these indices and 0.07 on ETFs. The text below is as written before that was known.

## Question and method

Do price and macro signals predict which of 49 US industries does better than its beta implies? Data from 1926, judged 1950–2022. Returns are residual (hedged with the market at a beta known
beforehand) and scaled by residual volatility; books have zero net and zero beta. Rules were committed before the first run (`1b2149c`). The holdout from 2023 was not loaded.

The beta estimator (252 days, 3-day overlapping returns, a fifth shrunk to one) was chosen before the study on the market exposure left after hedging, without looking at any strategy return.

## Evidence

Sharpe ratio after costs (one way 25 bp to 1997, 10 bp after; shorts 0.5% a year):

| Model | 1950–73 | 1974–97 | 1998–2022 | pooled (t) | t from 1998 | ten days late | passes |
|---|---|---|---|---|---|---|---|
| momentum | 1.06 | 0.20 | 0.41 | 0.56 (3.6) | 2.0 | 0.53 | yes |
| price (6 signals) | 0.99 | 0.50 | 0.21 | 0.56 (4.0) | 1.0 | 0.14 | yes |
| macro (4 sensitivities) | −0.62 | −0.18 | −0.02 | −0.27 (−2.1) | −0.1 | – | no |
| price + macro | 1.00 | 0.56 | 0.21 | 0.58 (4.1) | 1.0 | 0.19 | yes |
| boosted trees | 0.77 | 0.56 | 0.17 | 0.49 (3.6) | 0.8 | 0.00 | yes |

- Macro on top of price: +0.02, t 0.8. Trees do not beat the linear model.
- From monthly returns, momentum is 0.68, 0.14 and 0.42 by era and 0.41 pooled: the daily figures flatter the early years because index prices were slow.
- Longs hedged with the market earn 0.35 from 1998 and shorts 0.18, so a version without shorting industries is conceivable.
- Added at 5% volatility to stocks at 15%, 1998–2022: Sharpe 0.39 to 0.49, t 1.5, not proven.

## Decision

Four models meet the rules as written, which would allow a holdout test. It is not requested yet, because the industries cannot be bought and the estimated models have no evidence of their own after 1998.
Momentum was picked from the four **after** seeing the results. Next: the same rule, unchanged, on listed sector and industry ETFs. Only that version would be worth opening the holdout for.

## Checks

- Cutting all data after 1989 leaves the 1989 forecasts of all five models unchanged.
- An independent loop version of momentum has a correlation of 0.997 with the notebook.
- The leakage scan reports one blocker, the forward shift that builds the label. It is false: forecasts use labels only once complete, as the cut-off check shows.
- Section 6 of the notebook was added after the result and is not part of the rule.
