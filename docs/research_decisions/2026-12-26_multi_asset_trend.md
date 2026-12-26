# Research decision record — Multi-asset trend

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `macro-trend`                                                      |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject` — a near miss: t = 1.96 against a bar of 2                |
| **Notebook**     | `notebooks/10_strategy_research/13_multi_asset_trend.ipynb`        |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Does scaling a risk-balanced multi-asset mix by each asset's own trend beat holding the mix, at the same
volatility, after costs and the cost of cash?

## 2. Hypothesis & economic rationale

Investors react slowly and hedgers and central banks trade against moves, so asset classes trend; the gain
usually comes from long bear markets. Against it: weaker results since publication, and a long/flat book
gives up risk premium whenever it sits out. The rules were committed before the first run (`0d3dbe6`).

## 3. Universe & data

- **ETFs, 2008–2022:** SPY EFA EEM · IEF TLT · LQD HYG · GLD DBC.
- **Fund stand-ins, 1992–2007:** VFINX VEURX VPACX VEIEX · VFITX VUSTX · VWESX VWEHX · gold futures, PCRIX.
  They show whether the effect existed, not what could have been traded. They were chosen because they still
  have data today; as broad index and bond funds they carry little survivorship bias.
- Yahoo adjusted closes and FRED DTB3, snapshot `2026-12-26-macro`.
- **Known data errors:** three bond-fund returns (VUSTX 1992-12-11 and 1992-12-31, VFITX 1993-12-31) do not fit
  that day's yield move and look like badly adjusted distributions. Setting them to zero lowers t to 1.89.
- **Holdout 2023-01-01 → 2026-11-30: not loaded, still locked.** Older notebooks already ran momentum on some of
  these ETFs through it.

## 4. Signal & portfolio construction

`alpha_lab.strategies.macro_trend`. The benchmark sizes each asset to 10% volatility (63 days, at most 2x) with
equal risk per class. The trend book multiplies those weights by (score + 1) / 2; the score is the average sign of
the 3-, 6- and 12-month return over cash. Month-end rebalance, traded the next day, 10 bp (funds) or 3 bp (ETFs)
one-way, T-bill rate charged by the engine. One candidate, no selection.

## 5. Headline performance

Excess of cash, after costs. Pooled = both eras, each scaled to 10% volatility.

| Sharpe | trend | static mix | 60/40 | trend − static | t |
|---|---|---|---|---|---|
| Funds 1992–2007 | 0.94 | 0.89 | 0.54 | +0.05 | 0.37 |
| ETFs 2008–2022 | 0.78 | 0.46 | 0.59 | +0.32 | 2.33 |
| **Pooled** | **0.86** | **0.69** | **0.56** | **+0.18** | **1.96** |

## 6. Diagnostics

- **Bear markets** (at 10% volatility): 2000–02 +17% against +3% for the static mix, 2007–09 +9% against −10%, 2022 −3%
  against −17%. The fast 2020 fall was not avoided: −19% against −23%.
- **Timing, not just holding less:** against a constant position of the same average size, timing earned 1.4% a year
  in the ETF era (t = 2.3) and 0.7% in the fund era (t = 1.3). Most of it came from bonds (IEF, LQD), not equities.
- **Long/short is about as good as the static mix:** worse in the fund era (0.68 against 0.89), better in the ETF era (0.76
  against 0.46, t = 1.0). Adding the dollar did not help it. (Corrected 2026-12-26: the first version gave short
  proceeds no interest and showed 0.45 and 0.72.)

## 7. Robustness

- All 72 neighbouring settings have a positive pooled difference (0.02 to 0.19). Their median is +0.11, against +0.18
  for the declared setting, which is near the top of its range.
- In the fund era the median difference is +0.02: nothing. The evidence is from 2008 onward.
- At five times the costs the ETF-era difference is still +0.28; the fund-era one turns negative (−0.12).
- The t-stat runs from 1.82 to 2.06 depending on the number of lags. It sits on the bar, not clearly on either side.

## 8. Failure modes

Fast falls (2020), rebounds after a bear market, and periods when bonds neither trend nor diversify. The ETF-era result
leans on bond trends during a long fall in yields and the 2022 rise.

## 9. Decision

| rule | result | |
|---|---|---|
| 1. pooled difference with t > 2 | +0.18, t = 1.96 | **fails** |
| 2. positive in both eras | +0.05 and +0.32 | passes |
| 3. neighbours' median at least half | +0.11 of +0.18 | passes |
| 4. not below 60/40 | 0.86 against 0.56 | passes |

**`reject`** as an overlay that has been shown to add return. The bar was fixed in advance and is not moved for a near
miss, so the holdout was not opened. The result is not "trend does nothing": it lowered losses in every slow
bear market, and the plausible gain is about 0.1 in Sharpe, too small to confirm on 31 years.

**Reopen if** there is new evidence rather than a new setting: longer history from another source (index or futures
data before 1992), or forward results after 2026-11.

## 10. Next steps

- The two-era frame and the static mix are the benchmark for the other macro studies.
- Next: cross-asset carry on the same mix (term spread, credit spread, dividend yield, each against cash).
- Do not tune lookbacks here. Do not stack trend with a new signal and count its design-period gain as new evidence.

## 11. Appendix / supporting artifacts

- Tests: `tests/test_macro_trend.py`. Comparison at equal volatility: `alpha_lab.stats.tests.sharpe_difference`.
