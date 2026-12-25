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
| **Forecasting** | Holdout-masked labels (forward return, forward realized variance), walk-forward fit/predict with purging, skill against a baseline (QLIKE, Diebold–Mariano); splitters, block bootstrap | Cross-sectional rank target; rank-IC evaluation |
| **Portfolio** | Equal / inverse-vol / momentum / mean-variance weights, active MV, vol target, vol forecast → weights | Rank → tilt weights; risk parity |
| **Backtest** | Vector engine: 1-bar lag, commission, per-symbol slippage, perp funding, cost of cash; cost scenarios; metrics; Backtrader cross-check; append-only run log (trial count) | — |
| **Strategies** | P7 crypto book (5 sleeves, wired to the paper bot), congressional-flow book (rejected), sector and country momentum | — |
| **Analytics / stats** | Returns, scalar IC, risk contributions, CVaR, event study; rolling OLS; bootstrap Sharpe CI, deflated Sharpe, Newey-West t-stat | IC time series, quantile returns, decay; exposure; regimes |
| **Reporting** | Plotly equity / drawdown / monthly heatmap | A shared HTML report renderer (two per-study scripts exist) |
| **Execution** | `quant_bot_manager`: Binance broker (demo / testnet / gated live), runner, SQLite store, risk kill-switch, Streamlit cockpit, CLI | — |

What the research so far says about where to aim (`docs/research_decisions/`):

- Intraday (5m / 1h) technical and ML signals on BTC/ETH — killed by costs.
- Congressional flow expressed through sector ETFs — no edge.
- The daily five-sleeve crypto book — the only thing that reached paper trading.
- Forecasting ETF volatility with HAR instead of EWMA — a real but small gain, worth
  nothing for a monthly position size (parked).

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
  (`fred.load_cash_rate`) instead of a copy per book.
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

### Step 3 — forecast layer ✅ 2026-12

- **Contract — forecast panel** ([contracts](contracts/research_artifacts.md#forecast-panel)):
  an out-of-sample prediction of a named target over a stated horizon, indexed by
  decision time. Only a walk-forward run may produce one.
- `ml/targets.py` — `forward_realized_variance`, masked at the PM holdout
  (`data.holdout.mask_forward_labels`). Forward returns were already there
  (`data.holdout.safe_forward_returns`).
- `ml/walk_forward.py` — `walk_forward_predict`: fit on the past, predict the next block,
  for one series or a pooled `(time, asset)` panel. Lifted from notebooks 30 and 40, plus
  the purge they lacked.
- `ml/evaluate.py` — `qlike`, and `forecast_skill`: loss against a baseline on the same
  points, Diebold–Mariano t-stat, share of years won.
- `portfolio.vol_target.vol_sized_weights` — volatility forecast → weights.
- **Run log.** `utils.runlog.log_run` appends to `data/results/runs.jsonl` (config, data
  snapshot, metrics); `read_runs(study)` gives the number of distinct configurations a
  study evaluated — the trial count for a deflated Sharpe.
- **Rule** (in AGENTS.md). A model reaches the backtester only after it beats its naive
  baseline out of sample, by a rule written down before the results.

First study end to end: `notebooks/60_ml/01_volatility_forecast_sizing.ipynb` →
[decision record](research_decisions/2026-12-25_volatility_forecast_sizing.md), `park`.

Not built, because the first study did not need them — add with the study that does:
a cross-sectional rank target; rank-IC series, quantile returns and decay in
`analytics/factor.py`; rank → tilt weights.

### Studies on the forecast layer

In order of how predictable the target is:

1. **Volatility → position sizing** — done 2026-12, `park`. On 12 ETFs a per-asset HAR
   model beat EWMA on QLIKE by 19% in design and again on the 2023–2026 holdout, but the
   holdout alone was short of the pre-registered significance bar (t = 1.63) and sizing a
   monthly book by it changed nothing measurable. Crypto was not covered.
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
