# Research decision record — two layers: long-term allocation and tactical timing

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `two-layer-allocation`                                             |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | long-term: 80/20 `accept` as the benchmark · timing `combined`: `reject`, passed on 1976–2022 but failed the holdout 2023–2026 · `regions`, `resources`, `swap`: `reject` |
| **Notebooks**    | `21_strategic_allocation`, `22_tactical_timing`, `23_tactical_holdout` (opened 2026-12-26) in `notebooks/10_strategy_research/` |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

The user separated two decisions. **Long-term:** which fixed mix to hold, judged on return, Sharpe and drawdown, with 80% SPY and 20% TLT as the benchmark. **Tactical:** does
timing across regions, resources and bonds, as a strategy of its own, have a good Sharpe ratio over cash, levered at the cost of cash where needed?

## 2. Hypothesis & economic rationale

Long-term: assets that fall at different times make a mix easier to hold. Tactical: trends persist because investors adjust slowly. All rules were committed before the first run
(`6f5998c`). The timing design was changed from swaps against 80/20 to a stand-alone strategy at the user's request, before any result existed.

## 3. Universe & data

- `data.macro_panel.load_allocation_panel`, 1975–2022. ETFs; before them mutual funds; before them the Kenneth French regions and industries, Frankfurt gold and AQR
  commodity futures. Stand-ins pay fees. Correlation with the later ETF: Europe 0.99, Japan 0.95, energy 0.99, gold miners 0.91, copper miners 0.91.
- Regions are monthly before 1990 (Japan before 1996), so timing uses month-end data only. China has data from 2004.
- **Holdout 2023-01-01 → 2026-11-30: not opened.** Three annual Europe returns for 2025 were printed by accident while inspecting a file.

## 4. Signal & portfolio construction

`strategies.tactical`: hold the two strongest assets of a menu (average 3-, 6- and 12-month return) if they beat cash; each sized to 10% volatility; the rest in cash; borrowing at the T-bill
rate. `combined` is a third each of regions, resources and bonds.

## 5. Headline performance

Long-term mixes, 1975–2022, after costs:

| | CAGR | volatility | Sharpe | max drawdown | longest underwater | worst year |
|---|---|---|---|---|---|---|
| **80/20** | 11.2% | 14.0% | 0.52 | −43.5% | 4.8 y | −24.9% |
| 100 SPY | 11.6% | 17.6% | 0.47 | −55.2% | 6.6 y | −36.8% |
| 60/40 | 10.5% | 11.1% | 0.57 | −29.9% | 3.3 y | −22.8% |
| 70/20/10 gold | 10.7% | 12.4% | 0.53 | −37.0% | 4.2 y | −20.4% |
| 60/20/20 abroad | 11.0% | 12.9% | 0.54 | −44.3% | 4.4 y | −25.3% |
| all weather | 8.9% | 7.8% | 0.57 | −23.4% | 1.8 y | −18.9% |
| permanent | 7.8% | 7.1% | 0.47 | −17.2% | 1.9 y | −12.2% |

Timing, Sharpe over cash, 1976–2022:

| | 1976–91 | 1992–2007 | 2008–22 | pooled | t | always held | alpha to 80/20, t |
|---|---|---|---|---|---|---|---|
| **combined** | 0.69 | 0.96 | 0.53 | **0.73** | 5.0 | 0.57 | 3.3 |
| bonds | 0.64 | 0.50 | 0.42 | 0.52 | 3.5 | 0.32 | 2.5 |
| regions | 0.64 | 0.93 | 0.12 | 0.57 | 4.1 | 0.45 | 2.0 |
| resources | 0.08 | 0.46 | 0.39 | 0.31 | 2.1 | 0.35 | 1.1 |
| swap out of SPY | 0.23 | 0.12 | −0.04 | 0.11 | 0.8 | −0.24 | 2.2 |
| *80/20* | *0.44* | *0.49* | *0.55* | *0.49* | | | |

## 6. Diagnostics

The two layers together (after the result was known, not a test):

| | CAGR | volatility | Sharpe | max drawdown |
|---|---|---|---|---|
| 80/20 | 10.8% | 14.0% | 0.50 | −43.5% |
| 60/40 | 10.3% | 11.1% | 0.55 | −29.9% |
| 80% long-term, 20% timing levered twice | 11.3% | 12.1% | 0.58 | −35.2% |
| 80/20 with 50% timing on top, borrowed | 12.8% | 15.2% | 0.58 | −42.8% |

## 7. Robustness

- `combined`: neighbouring settings 0.55 to 0.80. Decided a month late 0.64. Without regions 0.55, without bonds 0.55, without resources 0.78.
- A separate monthly implementation gave 0.71.
- Borrowing at T-bills + 1.5% barely matters (0.73), because the strategy invests 57% of its capital on average.

## 8. Failure modes

- Timing itself adds 0.16 of Sharpe over always holding, with t = 1.5. That part is not proven.
- Over twenty rules have been tried in this direction; `combined` (alpha t = 3.3) would survive a correction for that, `bonds` (2.5) would not.
- Since 2011, on real ETFs only, 0.52 against 0.78 for 80/20. Fast crashes hurt it (1987, early 2020).
- Bond timing gained from decades of falling yields.

## 9. Decision

- **Long-term: keep 80/20.** 60/40 and 70/20/10 gold are calmer for slightly less return; that is a preference, not a finding.
- **Timing: `combined` was tested on the holdout and failed; see the section below.** Of past windows of that length 46% pass; with no true return 2% do.
- **Rejected:** `regions` alone (alpha t just under 2), `resources`, and `swap`. Do not tune them.

## 10. Next steps

- The holdout was opened once on 2026-12-26 with the user's go-ahead. It is used up for these twelve funds.

## 11. Appendix / supporting artifacts

- Tests: `tests/test_tactical.py`, `tests/test_long_history.py`.

## Holdout result, 2023-01-03 to 2026-11-30

Opened once, after the user's explicit approval. Code and rules unchanged since `ee16496`; unlocked in `0f788bf`.

| over cash, after costs | Sharpe ratio | return a year | volatility | worst drawdown |
|---|---|---|---|---|
| `combined` | 0.40 (t 0.8) | 2.4% | 6.2% | −9.0% |
| same assets, always held | 0.55 | 3.4% | 6.2% | −8.0% |
| 80/20 | 0.83 | 10.7% | 12.9% | −16.5% |
| 80/20 + half of `combined` | 0.80 | 11.9% | 14.9% | −17.1% |

Beats cash: yes. Beats always held: **no**. Improves 80/20: **no**. Drawdown limit: yes. Verdict by the rule: `reject`, no paper trading.

The gaps are within the noise (t −0.5 and −0.4). Over 1976–2026 the strategy has 0.71 and its timing part a t of 1.5. An independent loop version agrees (correlation 1.000).
