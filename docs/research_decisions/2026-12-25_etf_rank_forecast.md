# Research decision record — Cross-sectional ETF ranking vs 12-1 momentum

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `etf-rank-forecast`                                                |
| **Date**         | 2026-12-25                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject` — no candidate beat the baseline; holdout not opened      |
| **Notebook**     | `notebooks/60_ml/02_etf_rank_forecast.ipynb`                       |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Across 38 liquid multi-asset ETFs, can a model rank next-month returns better, out of
sample, than plain 12-1 momentum — and does a book holding its top third beat the book
holding the momentum top third, net of costs and the cost of cash?

## 2. Hypothesis & economic rationale

Cross-asset momentum is a documented premium, but 12-1 is one arbitrary window. Shorter
trend windows, distance from the 12-month high, one-month reversal, volatility and carry
each say something about relative returns, and a fitted combination might use them better
than one fixed rule. The prior was against it: a cross-section of 38 is small, monthly
relative returns are mostly noise, and every feature is public.

Universe, label, baseline, three candidates, the selection rule, one robustness check,
the holdout and the acceptance rule were **pre-registered** in the notebook before any
result was seen.

## 3. Universe & data

- **Universe (38):** SPY QQQ IWM MDY · XLB XLE XLF XLI XLK XLP XLU XLV XLY · EFA EEM EWJ
  EWG EWU EWA EWC EWZ EWY EWT EWH EWW FXI · TLT IEF SHY LQD HYG TIP AGG · GLD SLV DBC USO
  VNQ. Fixed up front: liquid, listed before mid-2007.
- **Date range:** 2007-07-02 → 2026-11-30 loaded. Design through 2022-12-31; scored on
  137 month-ends, 2011-07-29 → 2022-11-30. **Holdout 2023-01-01 → 2026-11-30 was not
  opened** (every `enforce` entry for this study in `data/results/pm_holdout_audit.jsonl`
  has 0 rows in the holdout and `allow=false`).
- **Data sources:** `load_prices(..., snapshot=…)` adjusted closes (total return) and
  `auto_adjust=False` closes (price only); `load_cash_rate` (FRED DTB3).
- **Data snapshot:** `2026-12-25`, pulled in a cloud session; not in the repo
  (`data/raw/` is gitignored).
- **Known gaps:** survivorship — all 38 funds still trade, and the list was written in
  2026. USO changed its holdings in 2020; no adjustment.

## 4. Signal & portfolio construction

- **Label:** `alpha_lab.ml.targets.forward_return_rank(r, 21)` — the cross-sectional rank
  of the next 21 trading days' total return.
- **Baseline:** rank of 12-1 momentum (`close.shift(21) / close.shift(273) - 1`, the
  convention of `portfolio.long_only.rolling_momentum_weights`).
- **Candidates:** `blend` — no fitting, the average rank of 12-1, 6-1, 3-1 momentum and
  distance from the 12-month high; `linear` — pooled OLS on seven ranked features (those
  four plus one-month return, 63-day volatility, trailing 12-month distributions);
  `lgbm` — pooled LightGBM on those plus SPY trend and SPY volatility, fixed
  hyper-parameters. Features are ranked across assets per day. Inline in the notebook.
- **Fit:** `walk_forward_predict` on daily rows, expanding, refit every 91 days, 21-day
  purge.
- **Score:** `analytics.factor.ic_series` (Spearman) at month-ends, compared with
  `ml.evaluate.forecast_edge` (Newey–West, 1 lag).
- **Portfolio:** top 12 by score, equal weight (`portfolio.long_only.momentum_weights`),
  monthly rebalance, traded one bar after the signal.
- **Costs:** 1 bp commission + 2 bp slippage one-way. **Cost of cash:** T-bill rate on
  gross-long weight; book returns are excess of cash.
- **Benchmark:** the momentum top-12 book, and all 38 equally weighted.

## 5. Headline performance

Design period only. Monthly decisions; books on daily data, 2011-07-29 → 2022-12-30.

**Ranking skill, 137 month-ends**

| | mean rank IC | t | edge over momentum | t | years won |
|---|---|---|---|---|---|
| `mom_12_1` (baseline) | 0.044 | 1.44 | — | — | — |
| `blend` | 0.042 | 1.43 | −0.002 | −0.11 | 5 of 12 |
| `linear` | 0.009 | 0.33 | −0.035 | −1.09 | 4 of 12 |
| `lgbm` | 0.056 | 2.16 | +0.012 | 0.31 | 6 of 12 |

Rule: own IC t > 2, edge t > 2, ≥ 60% of years. None passed.

**Top-12 books, excess of cash, net of costs**

| | CAGR | AnnVol | Sharpe | MaxDD | turnover / yr | t vs momentum | t vs equal weight |
|---|---|---|---|---|---|---|---|
| all 38, equal weight | 5.0% | 13.9% | 0.42 | −30.4% | 0.04 | −0.66 | — |
| `mom_12_1` | 6.1% | 15.4% | 0.46 | −32.8% | 2.3 | — | 0.66 |
| `blend` | 5.3% | 13.9% | 0.44 | −33.6% | 2.8 | −0.77 | 0.14 |
| `linear` | 2.4% | 18.3% | 0.22 | −42.4% | 4.1 | −1.40 | −1.05 |
| `lgbm` | 4.2% | 17.3% | 0.32 | −42.8% | 4.9 | −0.59 | −0.14 |

## 6. Diagnostics

- **Terciles:** annualized top-minus-bottom spread — momentum 3.2% (t = 0.87), `blend`
  2.7%, `lgbm` 1.4%, `linear` −1.0%. None distinguishable from zero.
- **By year:** momentum's IC ranges from −0.19 (2016) to +0.28 (2013); `lgbm` gains in
  momentum's bad years (2016, 2018) and gives it back in its good ones (2013–2015, 2022).
- **What `linear` learned:** its largest coefficient is on volatility — it ranks volatile
  funds high. That held in sample and not out of it, and the book it builds is the most
  volatile and the worst.
- **IC is not a book:** `lgbm` has the highest IC and a book that loses to equal weight.
  A rank label ignores volatility; top ranks went to the most volatile funds.
- **Power** (computed after the first design run; selects nothing): monthly rank IC has a
  standard deviation of about 0.33, as if the 38 funds were about 9 independent bets.
  Over 137 months an IC below 0.06 cannot be told from zero at t = 2, and a candidate
  needs an edge of 0.04 (`blend`) to 0.07 (`lgbm`) over momentum to show.
- **The pipeline finds a signal when there is one** (scratch check, design data): a
  feature carrying 30% of the answer gives IC 0.36; a model trained on labels shuffled
  across assets gives IC −0.006.
- Leakage scanner on the notebook: 0 blockers, 0 warnings.

## 7. Robustness

- [ ] Re-ran with shifted start date — not done.
- [ ] Re-ran on holdout — **not opened**, by the pre-registered rule.
- [x] Declared check — IC on every trading day instead of month-ends (2,873 days,
      Newey–West 21 lags): momentum 0.037, `lgbm` 0.066 (own t 3.3) but edge t 0.97 and
      6 of 12 years; `linear` −0.007; `blend` 0.029. Same verdict.
- [x] Newey-West SE — throughout.
- [x] Survivorship — universe fixed up front; see §3 for the caveat.
- [x] Same-day signal/execution check — features end at the close of `t`, labels start
      at `t+1`, `run_backtest` lags weights one bar.
- [ ] Cost sweep — not needed; nothing beats the baseline before costs.
- [x] Cost of cash charged.
- [ ] Capacity estimate — not relevant.

**Trials:** 6 configurations in `data/results/runs.jsonl` — 3 candidates × 2 samplings
(month-end, daily), design period only.

## 8. Failure modes

- **Breadth.** 38 funds in five groups behave like about nine bets; monthly relative
  returns are mostly noise, and no test of this length can confirm a plausible edge.
- **Rank label vs risk.** A model can earn a positive rank IC by sorting on volatility
  and still build a worse portfolio.
- **No new information.** Every feature is a transformation of the same prices momentum
  uses.

## 9. Decision

Rejected. No candidate passed the pre-registered rule, so the holdout stayed locked. The
two fitted models are worse than 12-1 momentum as portfolios, the no-fit blend is
indistinguishable from it, and momentum itself is not established on this universe over
2011–2022 (IC t = 1.44; book Sharpe 0.46 against 0.42 for holding everything, t = 0.66).
The more useful finding is the power calculation: at this breadth and horizon a ranking
model would need an IC above 0.10 to be confirmed in a decade, which is not a realistic
expectation.

**Status:** `reject`

## 10. Next steps

- Do not tune this — more features, other horizons, other learners — on the same data.
  Each variant is another trial against a test that cannot separate them.
- The 2023–2026 holdout is still unopened for cross-sectional questions on this universe.
- A ranking model needs more breadth to be testable — hundreds of names, which means a
  survivorship-free stock universe the loaders do not provide.
- This universe contains the sector and country funds that `strategies.sector_momentum`
  and `strategies.country_momentum` trade. Their backtests deserve the same two checks:
  the t-stat of the IC, and the comparison with holding everything.

## 11. Appendix / supporting artifacts

- Notebook: `notebooks/60_ml/02_etf_rank_forecast.ipynb` (committed without outputs;
  `pip install -e ".[ml]"` for LightGBM).
- Run log: `data/results/runs.jsonl`, study `etf-rank-forecast` (local, gitignored).
- Holdout audit: `data/results/pm_holdout_audit.jsonl`.
- Asness, Moskowitz & Pedersen (2013), *Value and Momentum Everywhere*; Grinold (1989),
  *The Fundamental Law of Active Management*.
