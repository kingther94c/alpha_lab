# alpha_lab roadmap

Each step is a thin, useful layer. Build the next one only when the previous one has
been used in real research. Skip anything that doesn't earn its keep.

Guiding rules (from CLAUDE.md):
- Small pure functions > frameworks.
- Extend existing submodules before adding new ones.
- Every new helper gets a one-line docstring; tests only for load-bearing ones.

---

## Where the package is (2026-12)

| Area | Built | Not built |
|------|-------|-----------|
| **Data** | yfinance, FRED (incl. the per-bar cash rate), Binance Vision klines + funding, congressional disclosures, Polymarket, local files; dated write-once snapshots of yfinance / FRED; calendars; alignment, forward returns, OHLCV resampling; PM-holdout lock with audit log | Snapshots are opt-in per call; most existing notebooks still download live |
| **Features** | zscore / winsorize / rank, train-only `Standardizer`, a leak-safe intraday feature set (truncation-tested) | A daily / monthly feature set for ETFs and futures (trend, carry, vol, macro) |
| **Forecasting** | Splitters (walk-forward, purged K-fold), block bootstrap | Labels, walk-forward fit/predict, evaluation against baselines. The loop lives in notebooks 30 and 40 |
| **Portfolio** | Equal / inverse-vol / momentum / mean-variance weights, active MV, vol target | Forecast → weights; risk parity |
| **Backtest** | Vector engine: 1-bar lag, commission, per-symbol slippage, perp funding, cost of cash; cost scenarios; metrics; Backtrader cross-check | A record of runs (how many configurations were tried) |
| **Strategies** | P7 crypto book (5 sleeves, wired to the paper bot), congressional-flow book (rejected), sector and country momentum | — |
| **Analytics / stats** | Returns, scalar IC, risk contributions, CVaR, event study; rolling OLS; bootstrap Sharpe CI, deflated Sharpe, Newey-West t-stat | IC time series, quantile returns, decay; exposure; regimes |
| **Reporting** | Plotly equity / drawdown / monthly heatmap | A shared HTML report renderer (two per-study scripts exist) |
| **Execution** | `quant_bot_manager`: Binance broker (demo / testnet / gated live), runner, SQLite store, risk kill-switch, Streamlit cockpit, CLI | — |

What the research so far says about where to aim (`docs/research_decisions/`):

- Intraday (5m / 1h) technical and ML signals on BTC/ETH — killed by costs.
- Congressional flow expressed through sector ETFs — no edge.
- The daily five-sleeve crypto book — the only thing that reached paper trading.

The edge available to one person is daily-to-monthly and low-turnover, on a few dozen
liquid instruments.

---

## The plan: one pipeline, with a forecast in the middle

Today a "signal" is already a weight panel, so there is no forecast to evaluate on its
own. The refactor makes the pipeline explicit:

```
data → features → forecast → weights → backtest → decision record → (execution)
```

### Step 0 — installable, docs true ✅ 2026-12

- `pyproject.toml` packages both legs; `execution` (ccxt, streamlit) and `ml` (lightgbm)
  extras declared; `dev` includes `execution`; unused `polars` dropped.
- README, this roadmap, architecture, contracts and package docstrings describe what exists.

### Step 1 — structure, no behaviour change ✅ 2026-12

- `backtest/` is the engine only; named strategies moved to `strategies/`.
- Cost of cash is in the engine (`run_backtest(cash_rate=)`), with one cash-rate loader
  (`fred.load_daily_cash_rate`) instead of a copy per book.
- `CostScenario` and `resample_ohlcv` lifted out of the crypto notebooks.
- The P7 book is pinned by a snapshot + no-lookahead test.

Checked by: both books bit-identical before/after on synthetic data, the P7 book
bit-identical on real 2022–2025 data, and the five edited notebooks reproducing their
previous outputs.

### Step 2 — data foundation ✅ 2026-12

- **Data snapshots.** `load_prices(..., snapshot="2026-12-25")` and
  `load_series(..., snapshot=...)` read each series from
  `data/raw/snapshots/<snapshot>/<source>/`, downloading its full history on first use
  and never again (`alpha_lab.data.snapshot`; write-once, with a `manifest.jsonl` of
  what was fetched when). Both books take `snapshot=`. Binance Vision archives are
  immutable and were cached already.
- **One timezone convention.** Daily data is indexed by tz-naive dates; crypto and
  intraday data are tz-aware UTC; nothing else. `data.align.daily_to_grid` is the one
  place the two meet, replacing a hand-rolled patch in the book, the bot's adapter and a
  script. Converting daily ETF data to UTC instants was considered and dropped: a daily
  close is a date, not an instant, and every ETF notebook relies on naive dates.
- **Cash-rate day count.** `load_cash_rate` charges each bar the calendar days elapsed
  since the previous one, on any grid, so a trading-day book pays a full year of cash
  (it paid 252/365 of it). It also falls back to the year table only on a network
  error — a bug in between used to be swallowed as "FRED is down".

Checked by: live, first-snapshot and network-cut reruns of the P7 book (bit-identical,
and unchanged from before), and `10_strategy_research/01_simple_cross_asset_momentum`
executed twice from one snapshot with the network cut the second time.

Still open: only that one notebook and the study template pass `snapshot=`; the other
yfinance notebooks still download live (backlog).

### Step 3 — forecast layer

- **Contract — forecast panel.** Wide frame, index = decision time, columns = asset,
  value = an out-of-sample prediction of a named target over a stated horizon. Only a
  walk-forward run may produce one.
- `ml/targets.py` — forward return, forward realized vol, cross-sectional rank of forward
  return; holdout-masked (wraps `data.align.forward_returns` and
  `data.holdout.safe_forward_returns`).
- `ml/walk_forward.py` — the fit → standardize-on-train → predict-OOS loop, lifted from
  notebooks 30 and 40.
- `ml/evaluate.py` — skill against a naive baseline (OOS R² vs zero / historical mean,
  QLIKE vs EWMA for volatility, rank IC by fold) and stability across folds.
- `analytics/factor.py` — IC time series, quantile returns, decay.
- `portfolio/` — forecast → weights (rank → tilt; vol forecast → sizing scalar).
- **Run log.** Append-only `data/results/runs.jsonl` (config, data snapshot, metrics), the
  same pattern as the PM-holdout audit log, so the deflated Sharpe gets an honest trial
  count instead of one counted by hand.
- **Rule.** A model reaches the backtester only after it beats its naive baseline out of
  sample — the P3 rule, made general.

Exit: one notebook under `notebooks/60_ml/` takes a target end to end and closes with a
decision record.

### First studies on the forecast layer (proposed, not decided)

In order of how predictable the target is:

1. **Volatility → position sizing.** Forecast next-period realized vol for the ETF and
   crypto universes; baseline EWMA. Judged by QLIKE and by whether a vol-targeted book's
   Sharpe / drawdown improves. Directly reusable by the P7 book's S5 and risk-budget sizing.
2. **Cross-sectional ranking.** Monthly rank of a few dozen ETFs from trend, carry, vol
   and macro features; baseline 12-1 momentum.
3. **Regime probability** as an on/off or de-risking switch.

Single-asset direction comes last: it is the least predictable target and the one the
intraday study already failed on.

---

## Parked from the earlier roadmap

Build only when a study needs it: exposure analytics (`analytics/exposure.py`), shrinkage /
PCA covariance and factor risk decomposition, a cvxpy optimizer with constraints, regime
classifiers, cointegration tests, the LLM extraction tooling, a shared HTML report renderer.

## Deliberately not on this roadmap

- Security master / ticker mapping service.
- CI / pre-commit / Docker.
- A config framework beyond YAML + `load_config`.
- Unified `BaseStrategy` or `BaseFactor` abstract classes.
- Adopting an external research framework wholesale. The universe is a few dozen
  multi-asset instruments plus perps with funding, and the parts worth keeping here
  (holdout audit, cost of cash, the research → execution handoff) are the repo's own.
- Building around time-series foundation models. Published out-of-sample results on daily
  returns are negative; one may be tried as a candidate model for the volatility target.

Live order routing and a bot registry used to be on this list. Both now exist in the
execution leg (`quant_bot_manager`), behind the real-money gates in AGENTS.md.

---

## Sequencing note

Each step ships with **one notebook in the matching topic folder** that exercises the new
helpers end to end. That notebook doubles as living documentation and a regression canary.
