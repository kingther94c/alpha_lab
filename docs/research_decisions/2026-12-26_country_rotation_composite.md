# Research decision record — Country rotation (carry, momentum, value, skewness)

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `country-composite`                                                |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject`                                                           |
| **Notebook**     | `notebooks/10_strategy_research/15_country_rotation_composite.ipynb` |
| **Report**       | none                                                               |
| **Supersedes**   | —                                                                  |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Does tilting an equal-weight country portfolio towards the countries that rank best on carry, momentum, value and
skewness together beat equal weight, at the same volatility, after costs?

## 2. Hypothesis & economic rationale

The four signals said little across nine unlike asset classes. Countries are the same kind of asset, so ranking them
compares like with like, and country momentum and value are documented since the 1970s. Against it: markets are more
integrated than in the 1990s. The rules were committed before the first run (`6e7db9b`).

## 3. Universe & data

- 25 single-country iShares ETFs: the 17 launched in 1996, then EWY EWT EWZ EZA FXI TUR EIDO INDA as each reaches
  252 days of history. All still trade, so countries that never got a lasting fund are missing (Russia, for one).
- 1998–2022, Yahoo and FRED DTB3, snapshot `2026-12-26-macro`. Single payouts above 5% of price are treated as capital
  gains and left out of the dividend yield (31 cases).
- **Holdout 2023-01-01 → 2026-11-30: not loaded, still locked.**

## 4. Signal & portfolio construction

Signals and rank-average tilt unchanged from the multi-asset composite (`features.cross_asset`,
`strategies.macro_composite.composite_tilt`). Weight = equal weight x (1 + tilt), rescaled to one. Long-only, month-end,
30 bp one-way to 2007 (the funds barely traded) and 10 bp after. One candidate.

## 5. Headline performance

| Sharpe, excess of cash | composite | equal weight | SPY | composite − equal weight | t |
|---|---|---|---|---|---|
| 1998–2007 | 0.60 | 0.62 | 0.20 | −0.02 | −0.3 |
| 2008–2022 | 0.17 | 0.19 | 0.48 | −0.02 | −0.6 |
| **Pooled** | **0.35** | **0.36** | **0.37** | **−0.02** | **−0.6** |

## 6. Diagnostics

- Each signal alone: carry −0.004, momentum −0.009, value −0.002, skewness −0.003. None is distinguishable from zero.
- Long/short after costs: composite Sharpe −0.13 (t = −0.7). Carry was +0.37 to 2007 and −0.32 after.
- Developed only −0.015; emerging only −0.071.

## 7. Robustness

32 neighbouring settings: median −0.013, best +0.010. Without costs +0.004; at three times the costs −0.06 (t = −2.1).

## 8. Failure modes

- **Price-only value.** Five-year reversal is a stand-in; the published country evidence uses book-to-market, which has no
  free point-in-time source here.
- **One common factor.** Country ETFs move together, and a long-only tilt on 25 of them changes little.

## 9. Decision

All four rules fail. **`reject`**, holdout not opened. The two portfolios correlate at 0.99, so the test would have picked up
a Sharpe gain of about 0.06: this is evidence that these signals add nothing here, not a lack of evidence.

**Reopen if** point-in-time country valuations (price-to-book or CAPE with publication dates) become available.

## 10. Next steps

- Do not repeat the same four signals on sectors or factors: fewer assets, shorter history, and no result here to extend.
- Macro state is the remaining planned study.

## 11. Appendix / supporting artifacts

- Signal tests: `tests/test_macro_composite.py`. Era pooling: `alpha_lab.analytics.returns.pool_at_vol`.
