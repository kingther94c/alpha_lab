# Research decision record — trend-steered overlay on an 80/20 core

> Status legend: `accept` · `accept_monitoring` · `needs_revision` · `reject` · `park`

---

## Header

| field            | value                                                              |
|------------------|--------------------------------------------------------------------|
| **Slug**         | `core8020-trend-overlay`                                           |
| **Date**         | 2026-12-26                                                         |
| **Researcher**   | Kelvin (run by Claude in a cloud session)                          |
| **Status**       | `reject`                                                           |
| **Notebooks**    | `17_core_8020_trend_overlay`, `19_trend_treasuries_1964`, `20_trend_real_assets_1975` in `notebooks/10_strategy_research/` |
| **Report**       | none                                                               |
| **Supersedes**   | the trend-overlay part of `2026-12-26_core8020_slate.md`           |
| **Superseded by**| —                                                                  |

---

## 1. Research question

Does an overlay of bonds, credit, gold and commodities, bought on borrowed money and scaled by trend, improve a core of 80% SPY and 20% TLT?

## 2. Hypothesis & economic rationale

These assets diversify equities, and trend avoids holding them through long declines. The overlay was found on 1992–2022, so its result
there is not evidence. Two checks on earlier years were pre-registered before they were run (`8086aa1`, `d360ae0`).

## 3. Universe & data

- Treasuries 1964–1991: par bonds priced from Treasury yields.
- Gold 1975–1998: daily Frankfurt fixing in marks at the same day's dollar fixing (Bundesbank). The mean difference from the World Bank's monthly
  averages is 0.2%. Commodities 1975–1998: AQR's monthly equal-weight futures portfolio, gross, charged 0.85% a year; gold 0.40%.
- No study here had used gold before 2000 or commodities before 2002.
- **Holdout 2023-01-01 → 2026-11-30: never opened.**

## 4. Signal & portfolio construction

As in notebook 17: each asset at 10% volatility, equal class shares, times one half, times (1 + trend score). Borrowing at T-bills + 1.5%, 10 bp one-way
in the early years.

## 5. Headline performance

Sharpe difference at equal volatility, after costs and borrowing.

| | trend vs core | t | trend vs fixed overlay | t | fixed vs core | t |
|---|---|---|---|---|---|---|
| 1992–2022, all assets (where it was found) | +0.12 | 2.3 | +0.07 | 2.9 | +0.05 | 1.2 |
| 1964–1991, Treasuries | −0.01 | −0.4 | +0.05 | 2.2 | −0.06 | −2.5 |
| 1975–1998, gold and commodities | +0.02 | 0.8 | +0.07 | 3.7 | −0.05 | −2.2 |
| 1975–1998, with Treasuries | +0.03 | 0.8 | +0.11 | 3.8 | −0.07 | −2.5 |

## 6. Diagnostics

Gold and commodities with trend, against the core: 1975–80 +0.14, 1981–89 −0.00, 1990–98 −0.03. Without 1979–80: −0.001.

## 7. Robustness

Borrowing at T-bills + 0.5% raises the 1975–1998 gain with Treasuries from +0.03 to +0.06; at + 3% it is −0.01.

## 8. Failure modes

Credit was not tested before 1992. Commodity volatility and trend had to be measured monthly. The early years charge today's borrowing spread.

## 9. Decision

**`reject`.** Three of four conditions held in 1975–1998. The third, a gain without the 1979–80 gold bubble, failed by a hair, but the gain itself was
only +0.02. Together with 1964–1991 there is no support outside the years the idea was found on.

**What does hold up:** trend beat a fixed holding of the same assets in all three samples. That says how to hold such assets, not that they
are worth borrowing for.

**Reopen if** the overlay needs no borrowing, as a new study with its own rules.

## 10. Next steps

- A sleeve *inside* the portfolio: let the 20% in TLT move between bonds, gold, commodities and T-bills by trend, with nothing borrowed. This changes the
  core, so it needs the user's decision first.

## 11. Appendix / supporting artifacts

- Loaders: `data/loaders/long_history.py`; test `tests/test_long_history.py`.
