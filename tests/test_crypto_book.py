"""Pin the P7 crypto book — the research → execution handoff.

``latest_target_weights`` is what the paper/live bot trades, so its numbers must not drift
when the module is moved or refactored. Synthetic seeded data, no network. The expected
values in ``SNAPSHOT`` were recorded from the implementation when this test was written;
if a change is *meant* to alter the strategy, re-record them deliberately (run this file
as a script) and say so in the commit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_lab.strategies import crypto_book as cb

PERP_LEGS = ["BTC.p", "ETH.p", "SOL.p", "BNB.p"]


def _synthetic_book(n: int = 420, seed: int = 7) -> cb.BookData:
    """A deterministic BookData: 4 perps, 2 spots, 8h funding, a credit proxy, a cash rate."""
    rs = np.random.RandomState(seed)  # legacy generator: its stream is frozen across numpy versions
    grid = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    perp = pd.DataFrame(
        100 * np.exp(np.cumsum(rs.normal(0.0005, 0.03, (n, 4)), axis=0)), index=grid, columns=PERP_LEGS
    )
    spot = (perp[["BTC.p", "ETH.p"]] * (1 + rs.normal(0, 0.001, (n, 2)))).rename(
        columns={"BTC.p": "BTC.s", "ETH.p": "ETH.s"}
    )
    funding = pd.DataFrame(
        rs.normal(0.0001, 0.0003, (3 * n, 4)),
        index=pd.date_range(grid[0], periods=3 * n, freq="8h", tz="UTC"),
        columns=PERP_LEGS,
    )
    hyg = pd.Series(80 * np.exp(np.cumsum(rs.normal(0.0001, 0.004, n))), index=grid)
    rf_daily = pd.Series(np.linspace(0.02, 0.05, n) / 365, index=grid)
    return cb.BookData(
        grid=grid, perp_close=perp, spot_close=spot, funding=funding,
        df_fund=cb._daily_funding(funding, grid), hyg=hyg, rf_daily=rf_daily,
        prices=pd.concat([spot, perp], axis=1), rf_source="synthetic", macro_source="synthetic",
    )


def _truncate(bd: cb.BookData, t: pd.Timestamp) -> cb.BookData:
    """The book as it would have looked on day ``t`` (nothing after ``t`` visible)."""
    grid = bd.grid[bd.grid <= t]
    return cb.BookData(
        grid=grid, perp_close=bd.perp_close.loc[:t], spot_close=bd.spot_close.loc[:t],
        funding=bd.funding.loc[: t + pd.Timedelta(hours=16)], df_fund=bd.df_fund.loc[:t],
        hyg=bd.hyg.loc[:t], rf_daily=bd.rf_daily.loc[:t], prices=bd.prices.loc[:t],
        rf_source=bd.rf_source, macro_source=bd.macro_source,
    )


def _snapshot(bd: cb.BookData) -> dict[str, float]:
    """Flatten the book's outputs into scalars that move if weights, timing or costs move."""
    sw = cb.sleeve_weights(bd)
    R, results, _ = cb.backtest_book(bd)
    combos, lev = cb.combine(R)
    out: dict[str, float] = {}
    for name, (w, _cols, _uf) in sw.items():
        out[f"{name}/abs_weight"] = float(w.abs().sum().sum())
        out[f"{name}/excess_sum"] = float(R[name].sum())
        out[f"{name}/turnover"] = float(results[name].turnover.sum())
        out[f"{name}/last_leverage"] = float(lev[name].iloc[-1])
    for c in combos.columns:
        out[f"{c}/sum"] = float(combos[c].sum())
    for method in ("equal_capital", "risk_budget"):
        for leg, v in cb.latest_target_weights(bd, method=method).items():
            out[f"target/{method}/{leg}"] = float(v)
    return out


SNAPSHOT: dict[str, float] = {
    'S1_carry/abs_weight': 385.5,
    'S1_carry/excess_sum': 0.012556312520290986,
    'S1_carry/turnover': 10.25,
    'S1_carry/last_leverage': 7.952843332337319,
    'S2_trend/abs_weight': 420.0,
    'S2_trend/excess_sum': 0.0930814861246485,
    'S2_trend/turnover': 31.5,
    'S2_trend/last_leverage': 0.18581291600330424,
    'S3_xsmom/abs_weight': 520.0,
    'S3_xsmom/excess_sum': 0.41599411894932375,
    'S3_xsmom/turnover': 52.333333333333336,
    'S3_xsmom/last_leverage': 0.1625325451498545,
    'S4_fundcontra/abs_weight': 217.5,
    'S4_fundcontra/excess_sum': -0.7200177148049917,
    'S4_fundcontra/turnover': 89.75,
    'S4_fundcontra/last_leverage': 0.26742568017011625,
    'S5_macro/abs_weight': 176.76408419602552,
    'S5_macro/excess_sum': -0.04513009657906403,
    'S5_macro/turnover': 10.621185031011766,
    'S5_macro/last_leverage': 0.310215319315868,
    'combo_eqcap/sum': -0.048703178757958515,
    'combo_riskbudget/sum': 0.04752015651977369,
    'combo_vt10/sum': 0.10471245229297557,
    'target/equal_capital/BNB.p': 0.1,
    'target/equal_capital/BTC.p': 0.23333333333333334,
    'target/equal_capital/BTC.s': 0.057940660900553255,
    'target/equal_capital/ETH.p': -0.08333333333333334,
    'target/equal_capital/ETH.s': 0.10794066090055326,
    'target/equal_capital/SOL.p': -0.1,
    'target/risk_budget/BNB.p': 0.01625325451498545,
    'target/risk_budget/BTC.p': 0.0507416111223372,
    'target/risk_budget/BTC.s': 0.017974080622637556,
    'target/risk_budget/ETH.p': -0.3948986417051799,
    'target/risk_budget/ETH.s': 0.4156162472395035,
    'target/risk_budget/SOL.p': -0.01625325451498545,
}


def test_book_matches_recorded_snapshot():
    got = _snapshot(_synthetic_book())
    assert got.keys() == SNAPSHOT.keys()
    for key, expected in SNAPSHOT.items():
        assert got[key] == pytest.approx(expected, rel=1e-9, abs=1e-12), key


def test_neutral_sleeves_are_neutral():
    sw = cb.sleeve_weights(_synthetic_book())
    carry = sw["S1_carry"][0]
    for coin in ("BTC", "ETH"):  # long spot / short perp, equal size
        assert (carry[f"{coin}.s"] + carry[f"{coin}.p"]).abs().max() == 0.0
    xs = sw["S3_xsmom"][0].dropna()
    assert xs.sum(axis=1).abs().max() < 1e-12  # demeaned ranks: dollar-neutral every day


def test_weights_use_no_future_data():
    """A weight on day t must be the same whether or not later days exist."""
    bd = _synthetic_book()
    full = cb.sleeve_weights(bd)
    for t in bd.grid[[120, 250, 400]]:
        past = cb.sleeve_weights(_truncate(bd, t))
        for name, (w, cols, _uf) in full.items():
            pd.testing.assert_series_equal(
                past[name][0][cols].iloc[-1], w[cols].loc[t], check_names=False, obj=f"{name}@{t.date()}"
            )


if __name__ == "__main__":  # re-record: python tests/test_crypto_book.py
    for k, v in _snapshot(_synthetic_book()).items():
        print(f"    {k!r}: {v!r},")
