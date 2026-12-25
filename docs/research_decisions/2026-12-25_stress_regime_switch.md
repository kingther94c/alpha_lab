# Research decision record — Stress-regime probability as a de-risking switch

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `stress-regime-switch`                                             |
| **Date**         | 2026-12-25                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject` — no candidate beat the baseline; holdout not opened      |
| **Notebook**     | `notebooks/60_ml/04_stress_regime_switch.ipynb`                    |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Can a model say, better than volatility alone does, how likely SPY is to be 5% or more
below today's close at some point in the next month — and does scaling exposure down by
that probability beat a 200-day moving-average switch and a volatility target?

## 2. Hypothesis & economic rationale

Drawdowns cluster where volatility is high, so a one-variable model on recent volatility
already separates calm from stressed markets; that is the baseline. Trend, distance from
the high, implied volatility and its premium over realized, the term spread and credit
spreads are what a risk manager watches and might add to it. The doubt was whether they
add anything beyond volatility out of sample, and whether a probability that mostly
restates volatility can do more for a portfolio than a volatility target.

Asset, label, baseline, three candidates, the selection rule, one robustness check, the
holdout and the acceptance rule were **pre-registered** in the notebook before any result.

## 3. Universe & data

- **Asset:** SPY, total return.
- **Date range:** 1993-01-29 → 2026-11-30 loaded. Design through 2022-12-31;
  out-of-sample forecasts 2001-01-29 → 2022-09-30 (5,454 days). **Holdout
  2023-01-01 → 2026-11-30 was not opened** (every `enforce` entry for this study in
  `data/results/pm_holdout_audit.jsonl` has 0 rows in the holdout and `allow=false`).
- **Data sources:** `load_prices` for SPY and `^VIX`; `load_series` for DGS10, DTB3,
  BAA10Y; `load_cash_rate`.
- **Data snapshot:** `2026-12-25`, pulled in a cloud session; not in the repo.
- **Known gaps:** every input other than SPY is used one day late (FRED publishes the
  next business day; VIX closes 15 minutes after SPY).

## 4. Signal & portfolio construction

- **Label:** `stress_ahead = 1` if `ml.targets.forward_max_drawdown(r, 21) <= -5%` — some
  close in the next 21 trading days is 5% or more below today's. True on 18.9% of design
  days.
- **Baseline:** `logit_vol` — walk-forward logistic regression on the log EWMA volatility
  alone. **Reference:** the base rate so far.
- **Candidates:** `logit_price` — logistic on eight SPY features (EWMA and 21-day
  volatility, volatility relative to its 1-year level, distance from the 200-day average,
  12-1 momentum, drawdown from the 12-month high, 21- and 5-day return); `logit_all` —
  plus VIX, VIX premium over realized, term spread, Baa spread and its 63-day change;
  `lgbm` — LightGBM on all thirteen, fixed hyper-parameters. Features inline in the
  notebook; scaling is inside each model's pipeline.
- **Fit:** `walk_forward_predict(proba=True)`, expanding, first fit after 8 years, refit
  every 91 days, 21-day purge.
- **Loss / test:** `ml.evaluate.brier`, `forecast_skill` (Diebold–Mariano, Newey–West 21
  lags, calendar years).
- **Portfolio:** SPY exposure `1 − p`, rebalanced weekly, traded one bar after the signal.
- **Costs:** 1 bp commission + 2 bp slippage one-way. **Cost of cash:** T-bill rate on
  the held weight; returns are excess of cash.
- **Benchmark:** buy and hold, a 200-day moving-average switch, a 10% volatility target
  capped at 1, and the baseline's own switch.

## 5. Headline performance

Design period only, daily data, 2001-01-29 → 2022-09-30.

**Probability forecast**

| | Brier | skill vs `logit_vol` | DM t | years won | AUC |
|---|---|---|---|---|---|
| base rate | 0.154 | −8.9% | −2.41 | 5 of 22 | 0.43 |
| `logit_vol` (baseline) | 0.142 | — | — | — | 0.70 |
| `logit_price` | 0.149 | −5.1% | −2.52 | 8 of 22 | 0.67 |
| `logit_all` | 0.156 | −10.3% | −3.89 | 7 of 22 | 0.62 |
| `lgbm` | 0.159 | −12.2% | −3.62 | 2 of 22 | 0.61 |

Rule: beat `logit_vol` with DM t > 2 and in ≥ 60% of years. None passed; each is significantly
worse than `logit_vol` on Brier.

**Switches, excess of cash, net of costs**

| | CAGR | AnnVol | Sharpe | MaxDD | avg exposure | timing / yr | timing t |
|---|---|---|---|---|---|---|---|
| buy and hold | 5.2% | 19.6% | 0.36 | −56.2% | 1.00 | — | — |
| 200-day switch | 5.7% | 11.0% | 0.56 | −20.5% | 0.72 | +1.1% | 0.49 |
| 10% volatility target | 4.0% | 10.2% | 0.43 | −28.1% | 0.71 | −0.5% | −0.44 |
| `1 − p`, `logit_vol` | 4.6% | 13.2% | 0.41 | −37.0% | 0.82 | −0.4% | −0.41 |
| `1 − p`, `logit_price` | 4.1% | 12.9% | 0.37 | −36.5% | 0.79 | −0.7% | −0.82 |
| `1 − p`, `logit_all` | 3.5% | 13.4% | 0.33 | −37.8% | 0.80 | −1.2% | −1.25 |
| `1 − p`, `lgbm` | 3.9% | 15.1% | 0.33 | −45.1% | 0.84 | −0.9% | −1.63 |

`timing` is the switch's return minus its average exposure times buy-and-hold's.

## 6. Diagnostics

- **The more inputs, the worse the point estimate.** Brier and AUC deteriorate from one
  feature to eight to thirteen to a tree model. Each model is significantly worse than
  volatility alone on Brier; the last step (`logit_all` → `lgbm`) is not significant on its
  own (t about −0.5), and the AUC differences were not tested.
- **Volatility alone is a real forecast:** 8% better than the base rate (t = 2.4), AUC
  0.70. The base rate's AUC is below 0.5, probably because an expanding mean is highest
  just after a crisis, when the next one is furthest away.
- **By year:** no clean pattern. `logit_all` loses most in 2003 and 2002, `lgbm` in 2002 and
  2003 — a year inside a bear market and the year after it — and both are worse than volatility alone in 2008.
- **No switch has positive timing except the 200-day rule, and that one is not
  significant.** The probability switches raise Sharpe slightly the way a volatility
  target does — by holding less when volatility is high — and give up return doing it.
- The leakage scanner flags the `StandardScaler` in the model factory. It is inside the
  pipeline that `walk_forward_predict` fits on each training fold, so it never sees
  evaluation rows. 0 blockers.

## 7. Robustness

- [ ] Re-ran with shifted start date — not done.
- [ ] Re-ran on holdout — **not opened**, by the pre-registered rule.
- [x] Declared check — a 7.5% drawdown (10.0% of days): `logit_price` −11.5% (t −2.84),
      `logit_all` −11.7% (t −3.21), `lgbm` −14.1% (t −2.59). Same verdict.
- [x] Newey-West SE — throughout.
- [x] Survivorship — one index fund.
- [x] Same-day signal/execution check — SPY features end at the close of `t`, other
      inputs at `t−1`, labels start at `t+1`, `run_backtest` lags weights one bar.
- [ ] Cost sweep — not needed; nothing beats the baseline before costs.
- [x] Cost of cash charged.
- [ ] Capacity — not relevant.

**Trials:** 6 configurations in `data/results/runs.jsonl` — 3 candidates × 2 thresholds,
design period only.

## 8. Failure modes

- **One history.** 22 years hold three bear markets, each of which began differently;
  5,454 overlapping 21-day labels are about 260 independent months.
- **The label is mostly a volatility label.** A 5% drawdown within a month is likelier
  when daily moves are larger, whatever their direction — which is why volatility alone
  does the job and why acting on it is a volatility target by another name.

## 9. Decision

Rejected. No candidate passed the pre-registered rule, so the holdout stayed locked.
Trend, drawdown, implied volatility, the term spread and credit spreads added nothing to
a one-variable volatility model out of sample — each richer model was significantly
worse than volatility alone — and even the baseline's probability earns no timing return as a
switch. What it does for a portfolio, a volatility target already does.

**Status:** `reject`

## 10. Next steps

- Do not add features or learners to this on the same data.
- The 2023–2026 holdout is still unopened for this question.
- For de-risking, the choice stays between the simple rules; this study gives no reason
  to replace them with a model, and no evidence that any of them times the market.

## 11. Appendix / supporting artifacts

- Notebook: `notebooks/60_ml/04_stress_regime_switch.ipynb` (committed without outputs;
  `pip install -e ".[ml]"` for LightGBM).
- Run log: `data/results/runs.jsonl`, study `stress-regime-switch` (local, gitignored).
- Holdout audit: `data/results/pm_holdout_audit.jsonl`.
- Faber (2007), *A Quantitative Approach to Tactical Asset Allocation*; Moreira & Muir
  (2017), *Volatility-Managed Portfolios*.
