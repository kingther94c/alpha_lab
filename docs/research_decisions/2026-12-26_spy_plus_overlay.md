# Research decision record — SPY plus an overlay, fixed or steered by macro state

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `spy-plus-overlay`                                                 |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | A, fixed overlay: `reject` at T-bills + 1.5% · B, macro state: `reject` |
| **Notebook**     | `notebooks/10_strategy_research/16_spy_plus_macro_overlay.ipynb`   |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

The core portfolio is 100% SPY and is never sold. (A) Does holding bonds, credit, gold and commodities on top, on borrowed
money, improve on it? (B) Does steering that overlay by the state of the economy beat holding it fixed?

## 2. Hypothesis & economic rationale

A: assets little related to equities add most to an investor who holds only equities. Against it: 1992–2022 contains a long
fall in yields, and private investors borrow above the T-bill rate. B: markets may be slow to price trends in growth,
inflation, policy and credit. The rules were committed before the first run (`421d0a9`).

## 3. Universe & data

- SPY; IEF TLT, LQD HYG, GLD DBC. ETFs 2008–2022, fund and futures stand-ins 1992–2007 (`data.macro_panel`).
- FRED UNRATENSA and CPIAUCNS (not seasonally adjusted, so not revised), used from the 25th of the following month; DGS2 and
  BAA10Y lagged one day. Snapshot `2026-12-26-macro`.
- **Holdout 2023-01-01 → 2026-11-30: not loaded, still locked.**

## 4. Signal & portfolio construction

Fixed overlay: half of a mix with each asset at 10% volatility and equal shares per class. Macro version: each weight times
(1 + score), `strategies.macro_state`. No shorts, at most 200% of capital, month-end, 10 bp (to 2007) or 3 bp one-way.
Borrowing costs T-bills + 1.5% a year.

## 5. Headline performance

As held, after costs and borrowing. CAGR includes the T-bill return.

| | CAGR | volatility | Sharpe | max drawdown | gross |
|---|---|---|---|---|---|
| 1992–2007 SPY | 10.1% | 16.5% | 0.43 | −47.5% | 100% |
| 1992–2007 SPY + fixed | 12.3% | 17.1% | 0.54 | −44.1% | 174% |
| 1992–2007 SPY + macro | 12.3% | 16.8% | 0.54 | −42.4% | 168% |
| 2008–2022 SPY | 8.7% | 20.7% | 0.48 | −51.9% | 100% |
| 2008–2022 SPY + fixed | 9.2% | 21.6% | 0.48 | −54.0% | 156% |
| 2008–2022 SPY + macro | 9.3% | 21.6% | 0.49 | −53.3% | 151% |

## 6. Diagnostics

| Overlay against | Sharpe difference | t |
|---|---|---|
| fixed vs SPY, borrowing at T-bills + 0.5% | +0.09 | 2.6 |
| **fixed vs SPY, + 1.5% (declared)** | **+0.06** | **1.6** |
| fixed vs SPY, + 3% | +0.01 | 0.1 |
| macro vs fixed | +0.01 | 0.4 |
| *trend vs fixed (seen data, see below)* | *+0.06* | *3.1* |

Total return in bear markets, SPY and SPY + fixed: 2000–02 −47% / −43%; 2007–09 −55% / −55%; early 2020 −33% / −38%; 2022 −18% / −24%.

## 7. Robustness

- A: 12 neighbouring settings +0.05 to +0.07. Leaving out any one class keeps at least +0.05. From 2008 it needs bonds: without rates
  the difference is −0.03.
- B: 36 neighbouring settings −0.01% to +0.24% a year. Without the policy indicator it is −0.29% a year.

## 8. Failure modes

Stocks and bonds falling together (2022), a rush for cash (2020), and any rise in borrowing costs. At 156–174% gross a margin
call is possible in a crash; the backtest does not model one.

## 9. Decision

| rule | A: fixed vs SPY | B: macro vs fixed |
|---|---|---|
| 1. t above 2 | **fails** (1.64) | **fails** (0.17) |
| 2. positive in both eras | passes | **fails** |
| 3. neighbours (A: and classes left out) | passes | passes |
| 4. A: drawdown at most 2 points deeper · B: any indicator left out | **fails** (2.1 points) | **fails** |

**Both `reject`.** The holdout was not opened.

**Reopen A if** the overlay can really be financed near T-bills + 0.5% (futures are the usual way), stated before the test.
**Do not reopen B** with other indicators on this sample.

## 10. Next steps

- **Overlay steered by trend.** It beat the fixed overlay in both eras here, but trend had already been tested on this data, so
  its t-stat is not evidence. The one honest test left is the holdout: fix the rule and the financing cost, then open it once.
- The core was changed to 80% SPY and 20% TLT later the same day; `17_core_8020_trend_overlay.ipynb` continues there.

## 11. Appendix / supporting artifacts

- Tests: `tests/test_macro_state.py`.
