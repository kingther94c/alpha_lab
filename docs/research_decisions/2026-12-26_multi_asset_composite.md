# Research decision record — Multi-asset composite (carry, momentum, value, skewness)

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `macro-composite`                                                  |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject`                                                           |
| **Notebook**     | `notebooks/10_strategy_research/14_multi_asset_composite.ipynb`    |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Does tilting a risk-balanced multi-asset mix towards the assets that rank best on carry, momentum, value and skewness
together beat holding the mix, at the same volatility, after costs and the cost of cash?

## 2. Hypothesis & economic rationale

Each signal is weak alone and they fail at different times, so their average could be steadier than its parts. Against
it: nine assets are few, and averaging cannot create an edge none of the parts has. The rules were committed
before the first run (`9d82704`).

## 3. Universe & data

- SPY EFA EEM · IEF TLT · LQD HYG · GLD DBC, each extended backwards with fund or futures returns; 1992–2007 and
  2008–2022. Yahoo and FRED DTB3, snapshot `2026-12-26-macro`. Three bad fund days set to zero.
- **Holdout 2023-01-01 → 2026-11-30: not loaded, still locked.**
- The same assets and years were used by the trend study, so momentum was not a fresh test.

## 4. Signal & portfolio construction

`alpha_lab.features.cross_asset` and `alpha_lab.strategies.macro_composite`. Carry = trailing distribution yield minus
T-bills; momentum = months 12 to 2 over cash; value = minus the five-year return over cash; skewness = minus one year's
daily skewness. Ranks averaged with equal weight and ranked again; weight = base x (1 + tilt). Long-only, month-end,
10 bp (to 2007) or 3 bp (after) one-way. One candidate.

## 5. Headline performance

| Sharpe, excess of cash | composite | static mix | 60/40 | composite − static | t |
|---|---|---|---|---|---|
| 1992–2007 | 0.79 | 0.89 | 0.55 | −0.10 | −1.16 |
| 2008–2022 | 0.50 | 0.46 | 0.59 | +0.04 | 0.43 |
| **Pooled** | **0.65** | **0.68** | **0.57** | **−0.03** | **−0.55** |

## 6. Diagnostics

Pooled Sharpe difference against the static mix:

| | alone | t | composite without it |
|---|---|---|---|
| Carry | −0.06 | −1.0 | +0.02 |
| Momentum | +0.11 | 1.4 | −0.17 (t = −2.8) |
| Value | −0.11 | −1.6 | +0.02 |
| Skewness | −0.11 | −1.7 | +0.01 |

Skewness changed sign between the eras (−0.32, then +0.11). Combining the composite with the trend overlay
gives +0.10 over the static mix, less than trend on the static mix alone (+0.15).

## 7. Robustness

All 32 neighbouring settings lie between −0.07 and +0.02, with a median of −0.03. Higher costs make it worse.

## 8. Failure modes

- **Too few assets of too many kinds.** Ranking a Treasury fund against gold on five-year reversal or skewness mostly expresses
  a lasting preference between asset classes: gold was underweight on average in both eras.
- **Crude carry.** A distribution yield ignores roll-down, expected default losses and commodity roll.

## 9. Decision

Rules 1 to 4 fail (t above 2, both eras, neighbours, without momentum); rule 5 passes. **`reject`**, holdout not opened.

This rejects the four signals *across asset classes with these inputs*. It says nothing about ranking similar assets
against each other, which is where most of the published evidence on value and momentum comes from.

**Reopen if** a proper carry measure becomes available (futures curves, option-adjusted spreads with history).

## 10. Next steps

- Reuse the signal functions and `composite_tilt` for country rotation: 18 comparable assets, most of them since 1996.
- Do not search for the subset or weights of these signals that works on this sample.

## 11. Appendix / supporting artifacts

- Tests: `tests/test_macro_composite.py`.
- The long/short diagnostic in the notebook was corrected after the first run: the engine pays no interest on short
  proceeds. The declared comparison is long-only and was not affected.
