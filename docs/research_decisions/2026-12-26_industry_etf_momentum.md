# Research decision record — residual industry momentum on listed ETFs

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `industry-etf-momentum`                                            |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject`                                                           |
| **Notebook**     | `notebooks/10_strategy_research/26_industry_etf_momentum.ipynb`    |
| **Follows**      | [`industry-relative`](2026-12-26_industry_relative.md)             |

## Question and method

Does the momentum rule of notebook 25, unchanged, survive the move from 49 paper indices to 31 listed funds? Nine sector funds plus the oldest fund for each narrower US industry, chosen before any
return was seen. Zero net, zero beta, 10 bp one way, shorts 0.5% a year, 2001–2022. Rules were committed before the first run (`e95ed36`). The holdout from 2023 was not loaded.

## Evidence

| Sharpe ratio after costs | 2001–11 | 2012–22 | all (t) |
|---|---|---|---|
| 31 ETFs | −0.18 | 0.37 | **0.07 (0.4)** |
| 49 indices | 0.03 | 0.42 | 0.23 (1.1) |
| indices with a fund | −0.03 | 0.25 | 0.10 (0.5) |

- Failed: significance, both halves, closeness to the indices. Passed: neutrality, robustness (the latter against a declared value close to zero).
- 1998–2000 gives 54% of the 1998–2022 return of the 49 indices (Sharpe ratio 1.38 in those three years). Notebook 25 did not notice this; its record is corrected.
- Before costs 0.23. Long side hedged with SPY 0.10. Added to SPY: no change.

## Decision

Reject. The test had about a 60% chance of passing its first rule if the true Sharpe ratio were 0.41, so momentum is not disproved, but nothing here justifies money. The better second half is not a reason to
continue: it was picked by looking, and its t is about 1.2.

## Checks

An independent loop version of the ETF book has a correlation of 1.000 and the same Sharpe ratio. Funds that closed are missing, a small bias in favour of the book. Notebook 25 gives the same numbers after its helpers moved to the package.
