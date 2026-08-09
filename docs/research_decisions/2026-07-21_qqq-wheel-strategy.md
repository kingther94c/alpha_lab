# Research decision — QQQ wheel strategy

| field | value |
|---|---|
| **Slug** | `qqq-wheel-strategy` |
| **Date** | 2026-07-21 |
| **Status** | `needs_revision` — positive synthetic result, not execution-grade evidence |
| **Runner** | `scripts/qqq_wheel_study.py` |
| **Report** | `reports/qqq_wheel_strategy_report.html` |

## Research question

Across the longest credible public-data history, how do cash-secured-put / covered-call
QQQ wheel variants behave across delta, tenor, volatility, rate, and trend regimes? Do
they beat QQQ buy-and-hold or a fairer beta-matched QQQ plus Treasury-cash portfolio?

## Data and method

- Main sample: 2001-01-23 through the last completed common QQQ/VXN session,
  2026-07-20 (6,409 observations). QQQ starts earlier, but VXN availability sets the
  credible option-proxy start.
- QQQ adjusted close and VXN are downloaded from Yahoo Finance; 3M T-bill carry uses
  FRED `DTB3`, lagged one observation before calendar-day accrual.
- Historical QQQ options are synthetic Black-Scholes marks using VXN, not a historical
  option chain. The baseline short-option fill is model mid less 5%, plus $0.65 per
  contract-equivalent.
- Entry strikes use prior-close spot, VXN, and rate; fills occur at the current close and
  earn no pre-entry same-bar return. Expiry transitions wait until the following session
  before opening the next leg.
- Main grid: put delta 10/20/30, call delta 15/25/35, and 10/21/42 trading-day tenor.
  All 27 cells are descriptive; none is promoted as a full-sample optimized policy.

## Headline result

The prespecified central specification — 20-delta put, 25-delta call, 21 trading days,
100% cash-secured collateral — produced:

| metric | balanced wheel | QQQ buy-and-hold | static beta match |
|---|---:|---:|---:|
| CAGR | 8.83% | 10.31% | 7.95% |
| Annual volatility | 17.66% | 24.43% | 15.75% |
| Maximum drawdown | -41.85% | -70.40% | -51.56% |
| QQQ beta | 0.645 | 1.000 | 0.645 |
| CAGR versus beta match | +0.89% | n/a | 0.00% |

The central wheel spent 55.8% of sessions in short puts, 39.6% in covered calls,
1.9% in assigned uncovered stock between legs, and 2.7% in cash. It wrote 171 puts,
received 25 put assignments, and had all 25 completed stock episodes called away.

## Interpretation

The model says the wheel reduced QQQ beta and drawdown while retaining a small positive
beta-adjusted return. That is not yet evidence of executable alpha:

- The 21-day block-bootstrap 95% interval for annual arithmetic return versus the static
  beta match is -2.26% to +4.16%, spanning zero.
- Reducing the VXN-to-strike-IV mapping from 1.0x to 0.9x turns the central specification's
  beta-matched excess negative. Raising it to 1.1x makes the result substantially better.
  Proxy mapping is therefore first-order model risk.
- The full grid is not uniformly positive versus beta match. High put delta / low call
  delta cells look strongest, while some low-put / high-call cells are negative. This is
  economically intuitive but also exposes how strongly results depend on upside capping
  and modeled short-vol premium.
- The wheel improves drawdown largely by replacing some QQQ beta with cash and short
  optionality. A beta-matched QQQ/T-bill portfolio is simpler, more liquid, and easier to
  tax and implement.

## Leakage audit

Static scan: 0 blockers. The two warnings are full-sample quantiles used only for VaR and
bootstrap diagnostics; neither enters a signal, parameter, or weight. Manual checks:

- [x] Prior-close signal and next-close execution.
- [x] T-bill observations forward-filled then lagged before accrual.
- [x] Rolling beta and 200-day regime labels are trailing and shifted one day.
- [x] Static full-sample beta is labelled ex-post attribution; a lagged rolling-beta
      comparator is reported separately.
- [x] No forward return enters option selection or portfolio construction.
- [x] Truncation-safety test proves all pre-cutoff equity values are invariant to later data.

Verdict on the code path: **trustworthy as a synthetic research model**. Verdict on the
headline performance: **not tradable as evidence until replaced with an executable
historical option chain and early-assignment model**.

## Decision

**`needs_revision`.** Do not prefer wheel over beta-matched QQQ plus Treasury cash based
on this report alone. The synthetic evidence is promising enough to justify a paid-chain
replication, especially for 10–21 day tenors, but not strong enough for live deployment or
parameter optimization.

## Required next study

1. Obtain 10–15+ years of QQQ option bid/ask, IV, delta, open interest, listed strikes,
   expiries, and corporate-action adjustments.
2. Model American early assignment, ex-dividend calls, pin/after-hours assignment, taxes,
   and account-specific collateral rules.
3. Freeze parameters on pre-2022 data and reserve 2022 onward as a sealed holdout.
4. Paper-monitor model mid versus executable bid and next-day unwind for 6–12 months.

## Supporting artifacts

- `src/alpha_lab/backtest/wheel.py`
- `tests/test_wheel.py`
- `scripts/qqq_wheel_study.py`
- `data/results/qqq_wheel_strategy/parameter_grid.csv`
- `data/results/qqq_wheel_strategy/model_sensitivity.csv`
- `data/results/qqq_wheel_strategy/regime_metrics.csv`
- `data/results/qqq_wheel_strategy/strategy_returns.parquet`
- `reports/qqq_wheel_strategy_report.html`
