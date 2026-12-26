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
| **Data** | yfinance, FRED (incl. the per-bar cash rate), Kenneth French portfolios, a US stock and bond panel from 1962, gold from 1968 (Bundesbank), commodity futures from 1877 (AQR), Binance Vision klines + funding, congressional disclosures, Polymarket, local files; dated write-once snapshots of yfinance, FRED, French, Bundesbank and AQR data; calendars; alignment, forward returns, OHLCV resampling; PM-holdout lock with audit log | Snapshots are opt-in per call; most existing notebooks still download live |
| **Features** | zscore / winsorize / rank, train-only `Standardizer`, a leak-safe intraday feature set (truncation-tested); carry, momentum, value and skewness across assets | A daily / monthly feature set for ETFs and futures (trend, carry, vol, macro) |
| **Forecasting** | Holdout-masked labels (forward return and its cross-sectional rank, forward realized variance, forward max drawdown), walk-forward fit/predict with purging, skill against a baseline (QLIKE, Brier, Diebold–Mariano, rank-IC edge); splitters, block bootstrap | A daily / monthly feature set in the package (the four studies built theirs inline) |
| **Portfolio** | Equal / inverse-vol / momentum / mean-variance weights, active MV, vol target, vol forecast → weights | Rank → tilt weights; risk parity |
| **Backtest** | Vector engine: 1-bar lag, commission, per-symbol slippage, perp funding, cost of cash; cost scenarios; metrics; Backtrader cross-check; append-only run log (trial count) | — |
| **Strategies** | P7 crypto book (5 sleeves, wired to the paper bot), congressional-flow book (rejected), sector and country momentum, multi-asset trend, composite and macro state, seven overlays on an 80/20 core (all rejected); tactical timing of regions, resources and bonds (passed its design rules, waiting for the holdout) | — |
| **Analytics / stats** | Returns, IC (scalar and per date), quantile returns, risk contributions, CVaR, event study; rolling OLS; bootstrap Sharpe CI, deflated Sharpe, Newey-West t-stat | IC decay; exposure; regimes |
| **Reporting** | Plotly equity / drawdown / monthly heatmap | A shared HTML report renderer (two per-study scripts exist) |
| **Execution** | `quant_bot_manager`: Binance broker (demo / testnet / gated live), runner, SQLite store, risk kill-switch, Streamlit cockpit, CLI | — |

What the research so far says about where to aim (`docs/research_decisions/`):

- Intraday (5m / 1h) technical and ML signals on BTC/ETH — killed by costs.
- Congressional flow expressed through sector ETFs — no edge.
- The daily five-sleeve crypto book — the only thing that reached paper trading; back to
  `needs_revision` now that costs are charged in full. Its in-sample Sharpe of 0.94 leans on the
  chosen settings: the median over their neighbourhood is 0.54.
- Its carry sleeve on its own (P6) — 0.6% a year after financing (rejected).
- Forecasting ETF volatility with HAR instead of EWMA — a real but small gain, worth
  nothing for a monthly position size (parked).
- Ranking 38 ETFs month by month with a fitted model — no better than 12-1 momentum,
  which is itself unproven at that breadth (rejected).
- Sizing the crypto macro sleeve by a better volatility forecast — the forecast passed its
  holdout bar narrowly, the sleeve earns less (rejected).
- A fitted stress probability as an equity de-risking switch — worse than volatility
  alone, no timing value (rejected).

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
- `ml/targets.py` — `forward_realized_variance`, `forward_return`,
  `forward_return_rank` (the cross-sectional rank) and `forward_max_drawdown`, all masked
  at the PM holdout (`data.holdout.mask_forward_labels`).
- `ml/walk_forward.py` — `walk_forward_predict`: fit on the past, predict the next block,
  for one series or a pooled `(time, asset)` panel. Lifted from notebooks 30 and 40, plus
  the purge they lacked.
- `ml/evaluate.py` — `qlike`, and `forecast_skill`: loss against a baseline on the same
  points, Diebold–Mariano t-stat, share of years won; `brier` for probabilities.
  `forecast_edge` does the same for scores where higher is better (rank IC).
- `ml/models.py` — `LogTarget`: fit on log y, predict y without the retransformation bias.
- `analytics/factor.py` — `ic_series` (rank IC per date) and `quantile_returns`.
- `portfolio.vol_target.vol_sized_weights` — volatility forecast → weights.
- **Run log.** `utils.runlog.log_run` appends to `data/results/runs.jsonl` (config, data
  snapshot, metrics); `read_runs(study)` gives the number of distinct configurations a
  study evaluated — the trial count for a deflated Sharpe.
- **Rule** (in AGENTS.md). A model reaches the backtester only after it beats its naive
  baseline out of sample, by a rule written down before the results.

Four studies run end to end on it, all under `notebooks/60_ml/` — one per kind of
forecast (a quantity, a ranking, a quantity feeding a live sleeve, a probability):
`01_volatility_forecast_sizing` →
[`park`](research_decisions/2026-12-25_volatility_forecast_sizing.md);
`02_etf_rank_forecast` → [`reject`](research_decisions/2026-12-25_etf_rank_forecast.md);
`03_crypto_vol_sizing` → [`reject`](research_decisions/2026-12-25_crypto_vol_sizing.md);
`04_stress_regime_switch` →
[`reject`](research_decisions/2026-12-25_stress_regime_switch.md).

Not built, because no study needed them: IC decay across horizons; rank → tilt weights
(the ranking study used the existing `portfolio.long_only.momentum_weights`).

### Studies on the forecast layer

In order of how predictable the target is:

1. **Volatility → position sizing** — done 2026-12, `park`. On 12 ETFs a per-asset HAR
   model beat EWMA on QLIKE by 19% in design and again on the 2023–2026 holdout, but the
   holdout alone was short of the pre-registered significance bar (t = 1.63) and sizing a
   monthly book by it changed nothing measurable.
2. **Cross-sectional ranking** — done 2026-12, `reject`. On 38 multi-asset ETFs neither a
   linear model nor LightGBM nor a multi-window blend ranked next-month returns better
   than 12-1 momentum (2011–2022); the holdout was not opened. Momentum itself is not
   established there (IC t = 1.4). The universe behaves like about nine independent bets,
   so a monthly ranking edge of plausible size cannot be confirmed in a decade.
3. **Crypto volatility → sizing the P7 macro sleeve** — done 2026-12, `reject` as a change
   to the sleeve. LightGBM on hourly realized variance beat EWMA by 16% in design and 21%
   on the 2024–2025 holdout (t = 2.03, a narrow pass that one more lag undoes). Sized by
   it, S5 hits its 25% target (it runs 28.5% today) and is steadier, but earns less in
   both periods (holdout Sharpe 0.25 vs 0.55, difference not significant).
4. **Stress-regime probability as a de-risking switch** — done 2026-12, `reject`. For SPY,
   trend, drawdown, VIX, term and credit spreads added nothing to a one-variable
   volatility model of "a 5% drawdown within a month" (2001–2022); every richer model was
   significantly worse than volatility alone on Brier, and no probability switch had a positive timing return. The
   holdout was not opened.

What the four say together: volatility is the forecastable thing, a fitted model can
forecast it better than EWMA, and a better volatility forecast has not made a better
portfolio. Relative returns and drawdown timing were not forecastable beyond their naive
baselines with these inputs. Single-asset direction was to come last; nothing here argues
for trying it.

### Review and hardening ✅ 2026-12

Every notebook in the repo was executed and both legs were reviewed line by line. What that found,
now fixed and covered by tests:

- **The engine charged half the trading costs.** Turnover is a half-sum of |Δw|; the one-way rate was
  applied to it. In-sample P7 falls from Sharpe 1.10 to 0.94 and CAGR 17.0% to 14.2%, its carry
  sleeve from 3.81 to 1.88. The rejected studies stay rejected; P7 went from
  `accept_monitoring` to `needs_revision`, P6 to `reject` after a financed rerun. Affected records carry a dated correction.
- **Month-end signals on weekends were dropped.** `resample("ME")` labels fall on a weekend about 30%
  of the time and the engine skipped them silently; it now raises, and `period_end_prices` gives the
  right labels. The sector and country momentum strategies were affected (corrected Sharpe about 0.05
  and −0.40: neither is an edge).
- **Execution:** legs whose target went to zero were never closed; one sub-lot leg aborted the rest of a
  rebalance; the drawdown switch missed one-shot runs and counted demo-faucet cash; stale or short feeds
  traded as signals; live limits could be loosened from the cockpit; demo and live shared one state store.
- **Data:** misaligned Binance bars after the 2018-02 outage, unfinished bars and truncated files in
  snapshots, silent fallbacks when a pinned series or a ticker was missing.
- `ruff check .` is clean over the whole repo, notebooks included.

Not verified: nothing has run against Binance itself since these changes — run the demo stack for a few
days before anything else.

---

## Next: multi-asset macro and ETF rotation

The main direction from here. Crypto stays as the baseline that exercised the infrastructure; no new
crypto studies are planned. **Macro comes first**: it spans the most independent bets, while rotation
inside one asset class (sectors above all) shares one large market factor.

| Order | Study | Universe | All series from | Compared with |
|---|---|---|---|---|
| 1 | Multi-asset macro. Trend, a four-signal composite and macro state: done, `reject` | equities, rates, credit, gold, commodities | 2008 as ETFs; 1992 with fund stand-ins | static risk-balanced mix; 60/40 |
| 2 | Country rotation on four signals: done, `reject` | 25 country ETFs | 1998 for 17 of them | equal weight |
| 3 | Sector rotation: on hold | 11 sector SPDRs | 2018 for all, 1999 for nine | SPY and equal weight |
| 4 | Factor rotation: on hold | MTUM, VLUE, QUAL, USMV, SIZE | 2013-07 | equal weight of the same factors |

**Multi-asset trend — done 2026-12-26, [`reject`](research_decisions/2026-12-26_multi_asset_trend.md), narrowly.**
Against a static risk-balanced mix at equal volatility it added 0.18 of Sharpe over 1992–2022 with t = 1.96, against a
bar of 2; almost all of it came after 2008. It did cut losses in slow bear markets. The holdout stays locked.

**Carry, momentum, value and skewness combined — done 2026-12-26,
[`reject`](research_decisions/2026-12-26_multi_asset_composite.md), clearly.** Tilting the same mix by the four signals changed
its Sharpe by −0.03. Only momentum helped; the other three diluted it. Across nine unlike assets these ranks say
little.

**The same four signals across 25 countries — done 2026-12-26,
[`reject`](research_decisions/2026-12-26_country_rotation_composite.md).** The change in Sharpe was −0.02, and the test was sharp enough
to see a gain of 0.06. Zero costs would not have helped. Sectors and factors have fewer assets and less history, so
running these signals there is on hold until there is a different idea to test.

**The core portfolio is 80% SPY and 20% TLT** (decided 2026-12-26, after a first version of 100% SPY): it is not sold, and
a study has to improve on it.

**SPY plus an overlay of bonds, credit, gold and commodities — done 2026-12-26,
[`reject`](research_decisions/2026-12-26_spy_plus_overlay.md).** Held fixed on borrowed money it added 0.06 of Sharpe (t = 1.6) at T-bills
+ 1.5%; the borrowing cost decides it. Macro state did not improve it. **Lead:** steering the overlay by trend did, in both
eras, on data where trend had already been seen.

**The 80/20 core plus a trend-steered overlay — done 2026-12-26, [`reject`](research_decisions/2026-12-26_core8020_trend_overlay.md)** (`notebooks/10_strategy_research/17_core_8020_trend_overlay.ipynb`).
On 1992–2022 it adds 0.12 of Sharpe (t = 2.3) at T-bills + 1.5%, and passes its gate. Rules and holdout code are committed
(`952a029`). A free test on 1964–1991 with Treasuries only did not support it: better than a fixed sleeve (+0.05), no better than the core
(−0.01). Gold and commodities in 1975–1998 gave the same picture: better than fixed (+0.07, t = 3.7), hardly better than the core (+0.02), and
not at all without 1979–80. **The holdout was never opened.** Lead: trend is a good way to hold these assets when nothing is borrowed.

**Seven published effects on the 80/20 core — done 2026-12-26, all [`reject`](research_decisions/2026-12-26_core8020_slate.md).** Low volatility,
variance premium, turn of the month, rebound after a fall, steep curve, stock factors, winter. Stock factors came closest (t = 3.6) but
added nothing after 2008.

**Two layers — studied 2026-12-26, [decision record](research_decisions/2026-12-26_two_layer_allocation.md).** From here the long-term allocation and the tactical
timing are separate strategies.
- *Long-term:* 80/20 stays the benchmark. No fixed mix was clearly better over 1975–2022; 60/40 was calmer for 0.7 points a year less.
- *Tactical, on its own capital against cash:* the combined timing of regions, resources and bonds **passed its design rules** (Sharpe 0.73 over 1976–2022, 80/20
  has 0.49). Swapping out of SPY did not work. It then failed the holdout (`23_tactical_holdout.ipynb`, see below).

**A forecasting framework with macro indicators — done 2026-12-26, [`reject`](research_decisions/2026-12-26_macro_forecast.md) for monthly timing of asset classes.** Universe, indicator library
(14 unrevised macro series), out-of-sample forecast and weights are separate parts (`data.macro_indicators`, `ml.return_forecast`). No indicator beat luck, and macro added nothing to trend.

**Forecasting infrastructure and relative industry returns — done 2026-12-26, [`reject`](research_decisions/2026-12-26_industry_relative.md).** Shared pieces for every study (`backtest.evaluation`,
`features.market_neutral`, `portfolio.neutral`, panel forecasts; guide: [forecasting_framework.md](forecasting_framework.md)). With beta taken out, 49 US industries are predictable, mostly before 1998;
macro sensitivities add nothing. The momentum rule on 31 listed ETFs earns a Sharpe ratio of 0.07 in 2001–2022 ([`reject`](research_decisions/2026-12-26_industry_etf_momentum.md)); more than half of its return
since 1998 came from 1998–2000.

**Tactical `combined`: holdout opened 2026-12-26, [`reject`](research_decisions/2026-12-26_two_layer_allocation.md).** 2023–2026 Sharpe ratio 0.40, against 0.55 for always holding the same assets and 0.83 for 80/20.
80/20 stays the benchmark and there is no timing candidate left. Data from 2023 on for its twelve funds is used up as a holdout.

**Forward record — started 2026-12-26.** With the history used up, new evidence has to come from time. `scripts/forward.py` records six frozen rules every month and scores them later
([how it works](forecasting_framework.md#forward-record), [current state](../experiments/forward/README.md)).
The framework stays. **Next: relative returns across 49 industries**, where there is far more evidence per month.

Mutual funds extend most asset classes to the early 1990s, which doubles the sample for the next studies.

**What the data allows** (checked 2026-12-25):

- Yahoo prices are clean for all of these: no gaps once a series starts. Histories are short. Fifteen years
  puts a standard error of about 0.26 on a Sharpe ratio, so only an edge of roughly 0.5 can be confirmed;
  five factor ETFs since 2013 cannot confirm much at all.
- **There is no valuation history for ETFs.** Yahoo has only today's P/E. Value has to be a price proxy
  (five-year reversal, as in Asness, Moskowitz and Pedersen) or a published source that is dated properly.
- FRED now serves only three years of the ICE high-yield spread; use `BAA10Y` or HYG/IEF prices.
- CPI, payrolls and industrial production are **revised**. FRED returns today's version, so using them as
  known at the time is lookahead. Start with market-priced series (curve, breakevens, credit, VIX); add
  the others only with release dates and first-release (ALFRED) values.

**Rules carried over from the closed studies:**

- Judge an overlay by what it adds to its benchmark at equal volatility, after costs, not by its own Sharpe.
- Design on data to 2022. 2023 onward is one shared holdout for all four studies, opened once per study.
  Study 02 left it locked for 38 overlapping ETFs, but older notebooks already ran momentum through it, so it is
  not fully clean for plain momentum.
- Plain 12-1 momentum starts from a poor prior: sectors 0.05, countries −0.40 (long/short, corrected).
- Report the neighbourhood of a setting, not just the setting: that is what sank P7.

**To build, each with the first study that needs it:** risk-balanced
weights with correlations. Built so far: macro-state score (`strategies.macro_state`), the multi-asset panel back to the 1980s
(`data.macro_panel`), carry, momentum, value and skewness signals (`features.cross_asset`), rank →
tilt (`strategies.macro_composite`), risk-balanced weights without correlations (`strategies.macro_trend`), comparison
at equal volatility (`stats.tests.sharpe_difference`).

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
