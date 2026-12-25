# Research decision record — Volatility forecast → position sizing

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `vol-forecast-sizing`                                              |
| **Date**         | 2026-12-25                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `park` — acceptance rule not met; forecast layer retained          |
| **Notebook**     | `notebooks/60_ml/01_volatility_forecast_sizing.ipynb`              |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Can a model forecast an ETF's realized variance over the next 21 trading days better, out
of sample, than EWMA — and does sizing positions by that forecast give a better
volatility-targeted book than sizing by EWMA, net of costs and the cost of cash?

## 2. Hypothesis & economic rationale

Volatility is persistent at several horizons at once. EWMA has one decay rate; a HAR
regression (Corsi 2009) mixes daily, weekly and monthly components, and range-based
estimators (Garman–Klass) measure a day's variance with far less noise than one squared
return. Both are public and old, so a modest gain was expected. The real question was
whether a modest statistical gain is worth anything when the forecast only sets a monthly
position size.

Everything below was **pre-registered** in the notebook before any result was seen: the
universe, the label, the baseline, three candidate models, the selection rule, one
declared robustness check, the holdout, and the acceptance rule.

## 3. Universe & data

- **Universe:** SPY QQQ IWM EFA EEM TLT IEF LQD HYG GLD DBC VNQ (12 ETFs), chosen for
  liquidity and history, fixed up front.
- **Date range:** 2007-07-02 → 2026-11-30. Design period through 2022-12-31; the first
  out-of-sample forecast is 2011-07-05 (four years of training). **Holdout
  2023-01-01 → 2026-11-30**, locked with `PMHoldout` and opened
  for one configuration only; re-executing the notebook repeats that same evaluation, which the audit
  log shows as further releases of the lock
  (`data/results/pm_holdout_audit.jsonl`); the walk-forward's last full fold ends
  2026-09-11.
- **Data sources:** adjusted daily OHLC via `load_prices(..., field=…, snapshot=…)`;
  3M T-bill via `load_cash_rate` (FRED DTB3).
- **Data snapshot:** `2026-12-25`. It was pulled in a cloud session and is not in the
  repo (`data/raw/` is gitignored). `END` is fixed, so a rerun on a later pull covers the
  same window; adjusted prices drift in the seventh digit.
- **Known gaps:** the label is close-to-close, so it includes overnight moves that the
  Garman–Klass features do not see. No ETF in the universe was delisted.

## 4. Signal & portfolio construction

- **Label:** `alpha_lab.ml.targets.forward_realized_variance(r, 21)` on daily log returns.
- **Baseline:** EWMA variance, λ = 0.94. Reference only: trailing 21-day variance.
- **Candidates:** `har` — one log-linear regression per asset on six features (log mean
  squared return over 5 / 22 / 66 days, log Garman–Klass variance over 1 / 5 / 22 days);
  `har_pooled` — the same, one model for all assets; `lgbm_pooled` — LightGBM on those
  plus trailing 5 / 22-day return and SPY's 22-day variance, fixed hyper-parameters.
  All predict log variance with Duan smearing (`ml.models.LogTarget`). Features inline in
  the notebook.
- **Fit:** `alpha_lab.ml.walk_forward.walk_forward_predict`, expanding window, refit
  every 91 days, last 21 days of each training fold purged.
- **Loss / test:** QLIKE; `alpha_lab.ml.evaluate.forecast_skill` (Diebold–Mariano with
  Newey–West, 21 lags, losses averaged across assets per day).
- **Portfolio:** each asset sized to 10% volatility from its forecast
  (`portfolio.vol_target.vol_sized_weights`, cap 2×), equal capital share, monthly
  rebalance. The books differ only in which forecast sets the size.
- **Costs:** 1 bp commission + 2 bp slippage one-way (`configs/backtest.yaml`).
  **Cost of cash:** T-bill rate on gross-long weight via `run_backtest(cash_rate=)`;
  all book returns are excess of cash.
- **Benchmark:** the EWMA forecast, and the EWMA-sized book.

## 5. Headline performance

Daily data. Forecast skill is `1 − QLIKE(model) / QLIKE(EWMA)`.

**Forecast, 21-day horizon**

| | design 2011-07 → 2022-12 | holdout 2023-01 → 2026-09 |
|---|---|---|
| `har` skill vs EWMA | 18.7% | 18.6% |
| Diebold–Mariano t | 2.39 | **1.63** |
| years won | 10 of 12 | 3 of 4 |
| assets won | 12 of 12 | — |
| bias (mean forecast ÷ mean realized) | 1.02 | 1.12 |
| `har_pooled` skill / t (design) | 17.7% / 2.20 | not evaluated |
| `lgbm_pooled` skill / t (design) | 13.1% / 2.49 | not evaluated |
| trailing 21-day skill | −13.9% | −14.3% |

**Sized book, excess of cash, net of costs**

| | design, EWMA | design, `har` | holdout, EWMA | holdout, `har` |
|---|---|---|---|---|
| CAGR | 3.2% | 2.8% | 3.7% | 3.6% |
| AnnVol | 6.7% | 5.8% | 7.1% | 6.2% |
| Sharpe | 0.50 | 0.50 | 0.54 | 0.61 |
| MaxDD | −15.0% | −14.7% | −8.2% | −7.1% |
| vol-of-vol (63-day) | 0.318 | 0.319 | 0.224 | 0.195 |
| gross leverage | 0.95 | 0.85 | 0.89 | 0.80 |
| turnover / yr | 0.90 | 0.75 | 0.83 | 0.67 |
| t-stat of return difference vs EWMA book | — | −1.39 | — | −0.13 |
| sleeve miss (see §6) | 0.37 | 0.34 | 0.32 | 0.29 |

## 6. Diagnostics

- **By year (design):** `har` lost to EWMA in 2012 (−33%) and 2017 (−17%), the calm
  years after a volatility spike, and won every other year (+12% to +35%).
- **By asset (design):** gain in all 12, from +10% (EFA) to +34% (LQD).
- **More model, less skill:** pooling cost a little; LightGBM was the weakest candidate
  and lost on one asset.
- **Leverage:** `har` forecasts are smoother, and the average of `1/σ` is lower for a
  smoother `σ`, so the `har` book runs about 10% less leverage. Compare the books on
  Sharpe and drawdown, not on return or volatility.
- **Sleeve miss** — added after the first design run, not a pre-registered criterion: the
  standard deviation of `log(realized vol / forecast vol)` at month-ends. A sleeve sized
  by EWMA typically runs 37% off its risk target, by `har` 34% (holdout: 32% vs 29%).
  That is what a 19% QLIKE gain buys at a monthly horizon.
- **No lookahead:** adding the holdout rows changed the design-period forecasts by exactly
  0; the repo's leakage scanner reports 0 blockers and 0 warnings on the notebook.

## 7. Robustness

- [ ] Re-ran with shifted start date (±1y) — not done.
- [x] Re-ran on holdout / out-of-sample window — skill the same size; significance short.
- [x] Neighbouring parameter values — only the declared 5-day horizon: skill 13.7%,
      DM t 5.7, 12 of 12 years (design). No other variant was tried.
- [x] Newey-West SE — DM t 2.39 (design), 1.63 (holdout).
- [x] Survivorship check — universe fixed up front; all 12 funds still trade.
- [x] Same-day signal/execution check — features end at the close of `t`, labels start at
      `t+1`, `run_backtest` lags weights one bar.
- [ ] Cost sweep — not done; the `har` book trades less than the EWMA book.
- [x] Cost of cash charged.
- [ ] Capacity estimate — not relevant at this size in these ETFs.

**Trials:** 7 configurations in `data/results/runs.jsonl` — 3 models × 2 horizons on the
design period, and `har` once on the holdout.

## 8. Failure modes

- Calm regimes after a spike: HAR reverts to its long-run level and over-forecasts while
  EWMA has already decayed (2012, 2017; holdout bias 1.12).
- The gain is statistical, not economic, at a monthly rebalance: both forecasts are good
  enough that the sizing barely differs.
- Yahoo's adjusted OHLC is the only source; a change in how it adjusts highs and lows
  would move the range features.
- The holdout for `har` at 21 days is now spent. Any further variant tested on
  2023–2026 is no longer out of sample.

## 9. Decision

Not accepted. The rule had two parts, both required on the holdout. The forecast part
failed: `har` beat EWMA by the same 19% as in design, but with a Diebold–Mariano t of
1.63 against a bar of 2. The sizing part passed as written (vol-of-vol 0.195 vs 0.224,
Sharpe 0.61 vs 0.54), but that is weak evidence: the two books' returns are statistically
indistinguishable (t = −0.13) and in the design period they were identical on both
measures. The forecast gain is probably real — same size in both periods, every asset —
but under four years of overlapping 21-day labels do not prove it, and a monthly position
size does not need it.

**Status:** `park`

Keep EWMA / trailing volatility for sizing. Nothing changes in `portfolio.vol_target` or
in the P7 book.

## 10. Next steps

- Revisit when the post-2022 sample is about two years longer, or for a use that trades
  more often than monthly — the 5-day horizon is where the forecast gain is clearest.
- If it is ever accepted, lift the HAR features from the notebook into `src/alpha_lab/`
  (backlog). The log-target wrapper was lifted when the crypto study needed it too.
- Next study on the forecast layer: cross-sectional ETF ranking against 12-1 momentum.

## 11. Appendix / supporting artifacts

- Notebook: `notebooks/60_ml/01_volatility_forecast_sizing.ipynb` (committed without
  outputs; `pip install -e ".[ml]"` for LightGBM).
- Run log: `data/results/runs.jsonl`, study `vol-forecast-sizing` (local, gitignored).
- Holdout audit: `data/results/pm_holdout_audit.jsonl`.
- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*;
  Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*.
