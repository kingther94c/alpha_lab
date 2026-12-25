# Research decision record — Crypto volatility forecast → sizing the P7 macro sleeve

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `crypto-vol-sizing`                                                |
| **Date**         | 2026-12-25                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject` as a change to S5 — forecast passed narrowly, sleeve not better |
| **Notebook**     | `notebooks/60_ml/03_crypto_vol_sizing.ipynb`                       |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Does a model built on hourly realized variance forecast the variance of the P7 book's S5
position (50/50 BTC/ETH spot) over the next few days better than EWMA — and is the sleeve
better when sized by that forecast than by its trailing 30-day estimate?

## 2. Hypothesis & economic rationale

The ETF study found a HAR model 19% better than EWMA and no use for it in a monthly
position size. S5 resizes daily, and crypto trades around the clock, so 24 hourly returns
measure a day's variance far better than one squared daily return — information neither
EWMA nor the sleeve's trailing window uses. Against it: the sleeve is in the market only
when the credit gate is on, its leverage is capped, and each resize pays 15–17.5 bp.

Series, label, baseline, three candidates, the selection rule, one robustness check, the
holdout and the acceptance rule were **pre-registered** in the notebook before any result.

## 3. Universe & data

- **Series:** the sleeve's own position, 50% BTC + 50% ETH rebalanced daily, Binance spot.
- **Date range:** 2017-09-01 → 2025-12-31. Design through 2023-12-31, out-of-sample
  forecasts from 2019-09-02 (1,547 days). **Holdout 2024-01-01 → 2025-12-31**, opened
  for one configuration only; re-executing the notebook repeats that same evaluation, which the audit
  log shows as further releases of the lock; the walk-forward's last full fold ends 2025-11-23 (693 scored days).
  **No 2026 data was loaded** — the crypto engagement's PM holdout (2026-01 → 2026-05)
  was not touched.
- **Data sources:** `binance_vision.load_klines` spot `1h` and `1d` for BTCUSDT, ETHUSDT;
  HYG via `load_prices`, T-bill via `load_cash_rate`.
- **Data snapshot:** Binance Vision archives are immutable; HYG and DTB3 from snapshot
  `2026-12-25` (pulled in a cloud session, not in the repo).
- **Known gaps:** 28 days before 2024 have fewer than 24 hourly bars (exchange outages;
  2018-02-08 has one). A return spanning a gap is kept, so the day's variation still counts.
  After the outage Binance stamped the bars of 2018-02-09 → 02-11 at 28 minutes past the hour;
  the loader puts them back on the hour.

## 4. Signal & portfolio construction

- **Label:** average daily realized variance (sum of squared hourly returns) over the
  next 5 days — `ml.targets.forward_realized_variance`.
- **Baseline:** EWMA of squared daily returns, λ = 0.94. **Incumbent (reference):** the
  sleeve's trailing 30-day variance of daily returns.
- **Candidates:** `har_rv` — log-linear HAR on realized variance over 1 / 5 / 22 days;
  `har_rv_plus` — plus 1- and 5-day return, downside-variance share, log EWMA; `lgbm` —
  LightGBM on the `har_rv_plus` features, fixed hyper-parameters. All fit in logs with
  `ml.models.LogTarget`. Features inline in the notebook.
- **Fit:** `walk_forward_predict`, expanding, first fit after 2 years, refit every 91
  days, 5-day purge.
- **Loss / test:** QLIKE; `forecast_skill` (Diebold–Mariano, Newey–West 5 lags, calendar
  quarters).
- **Portfolio:** S5 as in `strategies.crypto_book` — HYG 50-day credit gate, 25% target,
  2x cap, daily resize, one-day data delay — with only the volatility estimate swapped.
  With the incumbent estimate the notebook's `s5_weights` reproduces
  `crypto_book.sleeve_weights` to 1e-14 and the book's own S5 backtest to 1e-15
  (checked on 2022-04 → 2023-12).
- **Costs:** the book's slippage, 15 bp (BTC) / 17.5 bp (ETH) one-way. **Cost of cash:**
  T-bill rate on held weight; returns are excess of cash.
- **Benchmark:** EWMA for the forecast; the incumbent sleeve for the sizing.

## 5. Headline performance

Daily data, 365 bars a year.

**Forecast, 5-day horizon** (skill = `1 − QLIKE / QLIKE(EWMA)`)

| | design 2019-09 → 2023-11 | holdout 2024-01 → 2025-11 |
|---|---|---|
| `lgbm` skill vs EWMA | 15.5% | **21.5%** |
| Diebold–Mariano t | 2.42 | **2.03** |
| quarters won | 13 of 18 | 4 of 8 |
| bias (mean forecast ÷ mean realized) | 1.06 | 1.18 |
| `har_rv` skill / t (design) | 12.4% / 2.21 | not evaluated |
| `har_rv_plus` skill / t (design) | 11.7% / 2.15 | not evaluated |
| incumbent trailing-30 vs EWMA | −22.8% (t −3.7) | −24.6% (t −3.3) |

**Sleeve S5, excess of cash, net of slippage**

| | design, incumbent | design, EWMA | design, `lgbm` | holdout, incumbent | holdout, EWMA | holdout, `lgbm` |
|---|---|---|---|---|---|---|
| CAGR | 16.6% | 17.3% | 12.3% | 11.4% | 7.0% | 3.2% |
| AnnVol | 22.5% | 21.3% | 19.1% | 25.6% | 24.5% | 22.4% |
| Sharpe | 0.80 | 0.86 | 0.70 | 0.55 | 0.40 | 0.25 |
| MaxDD | −32.7% | −30.1% | −29.9% | −23.8% | −23.9% | −22.2% |
| vol in market (target 25%) | 28.6% | 27.1% | 24.4% | 28.4% | 27.2% | 24.9% |
| vol-of-vol | 0.162 | 0.138 | 0.108 | 0.137 | 0.119 | 0.111 |
| turnover / yr | 6.2 | 6.2 | 8.4 | 6.9 | 7.3 | 9.9 |
| slippage / yr | 2.0% | 2.0% | 2.7% | 2.2% | 2.4% | 3.2% |
| t-stat of return difference vs incumbent | — | 0.23 | −1.13 | — | −1.66 | −1.90 |

## 6. Diagnostics

- **By year (design):** `lgbm` beat EWMA every year (+2% in 2023 to +29% in 2019); the
  two linear HAR models lost in 2023 (−13%).
- **Hourly vs daily:** realized variance from hourly returns averages 1.13× the squared
  daily return — hourly returns are slightly negatively autocorrelated across the day.
- **Where the Sharpe gap comes from** (added after the holdout was opened; explains,
  decides nothing). The sleeve's gross return per year splits into average leverage ×
  average position return (*static*), the covariance of leverage with the next day's
  return (*timing*), and slippage:

  | | design: static | timing | cost | holdout: static | timing | cost |
  |---|---|---|---|---|---|---|
  | incumbent | 25.4% | −4.9% | −2.0% | 15.2% | +3.0% | −2.2% |
  | EWMA | 24.5% | −3.7% | −2.0% | 14.8% | −0.8% | −2.4% |
  | `lgbm` | 22.8% | −6.2% | −2.7% | 13.7% | −3.1% | −3.2% |

  Against the incumbent on the holdout, `lgbm` gives up 6.2% a year in timing, 1.5% in
  average leverage (it over-forecasts by 18%) and 1.0% in slippage. This is arithmetic, not
  a mechanism: the timing gap has a t-stat of −1.6 on the holdout and −0.4 in design.
  The obvious story — volatile days are followed by rebounds, so a sharper forecast steps
  out too early — is a hypothesis these data do not support: returns after the most volatile
  10–20% of days do not differ significantly from the rest in either period (t 1.1–1.5 in
  design, −0.1–0.6 on the holdout), and in design EWMA is sharper than the incumbent with
  *less* negative timing.
- **`vol_of_vol` was corrected before the holdout was opened.** As first written it
  needed 60 consecutive in-market days and used 45 days of 1,547; it is now computed on
  the in-market days strung together.
- No lookahead: adding the holdout rows changed the design-period forecasts by exactly 0;
  leakage scanner 0 blockers, 0 warnings.

## 7. Robustness

- [ ] Re-ran with shifted start date — not done.
- [x] Holdout — forecast skill held (21.5%), but its significance is fragile: t = 2.03 with the
      pre-registered 5 Newey–West lags, below 2 with 6 or more, and the best 5% of days carry
      the whole gain (in design too). The sleeve result has the same sign in both periods.
- [x] Declared check — 1-day horizon, design: `lgbm` +14.6% (t 4.31), `har_rv` +12.7%
      (t 3.94). Same ordering.
- [x] Newey-West SE — throughout.
- [x] Survivorship — one pre-defined series.
- [x] Same-day signal/execution check — features end at the close of `t`, labels start
      at `t+1`; the sleeve lags every estimate one more day, as the book does, and
      `run_backtest` lags weights one bar.
- [ ] Cost sweep — not done; lower costs would narrow the gap by at most 1.0% a year.
- [x] Cost of cash charged.
- [ ] Capacity — not relevant at this size.

**Trials:** 7 configurations in `data/results/runs.jsonl` — 3 models × 2 horizons on the
design period, and `lgbm` once on the holdout.

## 8. Failure modes

- A volatility forecast controls risk; it does not add return.
- Sizing is second-order in this sleeve: it is in the market 60–80% of the time at an
  average leverage of 0.4–0.5 against a cap of 2; the credit gate decides most of the P&L.
- Two years of holdout, one asset pair, one bull market. The return differences are not
  statistically significant in either direction.
- The incumbent's window and target were chosen on data through 2025, so it is in-sample
  over the holdout — a handicap for the challenger, though the design period shows the
  same ordering.

## 9. Decision

Rejected as a change to S5's sizing. The rule needed, on the holdout, a forecast that
still beats EWMA (passed, narrowly: 21.5%, t = 2.03), a steadier sleeve (passed: vol-of-vol
0.111 vs 0.137, and 24.9% volatility against a 25% target where the incumbent runs 28.4%), and a
net Sharpe not lower by more than 0.05 (failed: 0.25 vs 0.55). The forecast gain has the
same sign and size in design and on the holdout, and cleared the pre-registered bar with nothing
to spare. It makes the sleeve a more exact volatility target, and a more exact volatility target
has earned less here — a difference that is itself not statistically significant.

**Status:** `reject`

`strategies.crypto_book` is unchanged.

## 10. Next steps

- Leave S5 as it is. Worth knowing: when in the market it runs at about 28.5% volatility,
  not the 25% its target says, because its 30-day estimate lags.
- The 2024–2025 holdout is spent for this question.
- The forecast is the better number wherever variance itself is wanted, such as risk reporting.
- If a second study needs them, lift the hourly realized-variance features from the
  notebook (backlog).

## 11. Appendix / supporting artifacts

- Notebook: `notebooks/60_ml/03_crypto_vol_sizing.ipynb` (committed without outputs;
  `pip install -e ".[ml]"` for LightGBM; first run downloads about 400 monthly Binance
  archives).
- Run log: `data/results/runs.jsonl`, study `crypto-vol-sizing` (local, gitignored).
- Holdout audit: `data/results/pm_holdout_audit.jsonl`.
- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*;
  Moreira & Muir (2017), *Volatility-Managed Portfolios*.

**Corrected 2026-12-25, after an internal review.** The first version charged half the
slippage (an engine bug: costs were applied to half the notional traded) and lost three days of
2018 to misaligned bars; it also called the forecast "confirmed" and offered the rebound story as
the reason. Numbers above are from the corrected code. The verdict did not change.
