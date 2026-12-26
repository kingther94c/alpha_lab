# Forecasting framework

How a predictive study is put together here. Each step is a separate part with its own tests, so a new study changes one step and keeps the rest.
Examples: `notebooks/10_strategy_research/24_macro_forecast_framework.ipynb` (will this asset beat cash?) and
`25_industry_relative_forecast.ipynb` (which industry will beat the others?).

| Step | Question it answers | Code |
|---|---|---|
| 1. Universe | Which assets, back to when, including the ones that died? | `data.macro_panel`, `data.industry_panel` |
| 2. Signals | What was known at the time? | `data.macro_indicators`, `features.cross_asset`, `features.transforms` |
| 3. Take out the market | What did the asset do beyond its beta? | `features.market_neutral` |
| 4. Forecast | Estimated on the past only, renewed over time | `ml.return_forecast`, `ml.walk_forward` |
| 5. Is it a forecast? | Better than a naive guess, and than luck? | `analytics.factor.ic_series`, `ml.evaluate` |
| 6. Weights | How much of each? | `forecast_weights` (against cash), `portfolio.neutral` (against each other) |
| 7. Is it money? | After costs, cash and borrowing, in every era? | `backtest.evaluation`, `backtest.metrics.scorecard` |
| 8. Record | | `docs/research_decisions/` |

## Two kinds of question

- **Against cash (timing):** will this asset earn more than T-bills? Few independent bets, so weak effects cannot be found. Label: return over cash divided by volatility.
- **Against each other (selection):** which of many assets does better? Many bets a month. Label: the **residual** return divided by residual volatility.

## Beta and volatility differ between assets

Utilities have a beta near 0.65, software near 1.35; coal is more than twice as volatile as utilities. Without care, a ranking of raw returns is a ranking of betas after a strong market, and the book is a bet
on the market. So in a selection study:

1. **Label and price signals use residual returns:** the return minus *yesterday's* beta times the market (`rolling_beta`, `residual_returns`).
2. **The label is divided by residual volatility,** so wild industries do not dominate the estimates.
3. **Weights** are score over volatility, then corrected to zero net and zero beta (`neutral_weights`).
4. **Check it:** the beta of the finished book over the sample, and in rising and falling markets, must be near zero.

## Rules that every study follows

- Rules are committed before the first run, with the bar for the number of things tried.
- A label at `t` is the return after `t`. A forecast at `t` uses labels complete by `t`. Test: change everything after `t` and the forecast at `t` must not move.
- Macro series that are revised later are not used, unless as first published.
- Design on data to 2022. The holdout from 2023 is opened once per finalist, with the user's go-ahead.
- Report what the study could have found: plant a signal of known strength and see how often it is detected.

## Forward record

`python scripts/forward.py` writes what every frozen rule decides at month-end into `experiments/forward/ledger.csv` and scores earlier decisions in `experiments/forward/README.md`. It places no orders.

- A decision earns from the first close **after** it was recorded. Running late starts it late; nothing is filled in backwards.
- The ledger is append-only, and each month is committed: the commit time is the evidence.
- Rules are frozen in `backtest.forward.RULES`, and `tests/test_forward.py` fails when one of them changes. To try something new, add a rule under a new name.
- A new idea can go in on the day it is written down, whatever its author has already seen of the past.
