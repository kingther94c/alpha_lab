"""Tactical timing: the strongest assets or cash, sized by volatility, with no later data. Plus the scorecard."""

import numpy as np
import pandas as pd
import pytest

from alpha_lab.backtest.metrics import scorecard
from alpha_lab.data.loaders.french import _first_market_column
from alpha_lab.strategies.tactical import leaders, size_by_monthly_vol

MONTHS = pd.date_range("2000-01-31", periods=60, freq="ME")


def _levels(**monthly):
    return pd.DataFrame({k: (1 + v) ** np.arange(60) for k, v in monthly.items()}, index=MONTHS)


CASH = _levels(cash=0.003)["cash"]


def test_the_two_strongest_are_held():
    p = _levels(SPY=0.01, A=0.03, B=0.02, C=0.015)
    assert leaders(p, CASH, ["A", "B", "C"]).iloc[-1].to_dict() == {"SPY": 0.0, "A": 0.5, "B": 0.5, "C": 0.0}


def test_empty_slots_stay_in_cash():
    p = _levels(SPY=0.02, A=0.03, B=0.01, C=-0.01)
    assert leaders(p, CASH, ["C"]).iloc[-1].sum() == 0.0
    assert leaders(p, CASH, ["A", "B"], than="SPY").iloc[-1].to_dict() == {"SPY": 0.0, "A": 0.5, "B": 0.0, "C": 0.0}


def test_nothing_is_held_before_there_is_history():
    assert (leaders(_levels(A=0.03), CASH, ["A"]).iloc[:12] == 0).all().all()


def test_sizing_gives_each_asset_the_target_volatility():
    rng = np.random.default_rng(0)
    p = pd.DataFrame({"A": 1 + rng.normal(0, 0.06, 60), "B": 1 + rng.normal(0, 0.002, 60)}, index=MONTHS).cumprod()
    w = size_by_monthly_vol(pd.DataFrame(0.5, index=MONTHS, columns=["A", "B"]), p)
    vol = p["A"].pct_change().iloc[-36:].std() * np.sqrt(12)
    assert w["A"].iloc[-1] == pytest.approx(0.5 * 0.10 / vol)
    assert w["B"].iloc[-1] == 1.0                             # capped at twice its share


def test_later_data_does_not_matter():
    rng = np.random.default_rng(0)
    p = pd.DataFrame(1 + rng.normal(0.005, 0.05, (60, 3)), index=MONTHS, columns=["A", "B", "C"]).cumprod()

    def weights(n):
        return size_by_monthly_vol(leaders(p.iloc[:n], CASH.iloc[:n], ["A", "B", "C"]), p.iloc[:n])

    pd.testing.assert_frame_equal(weights(60).iloc[:40], weights(40), check_freq=False)


def test_scorecard_measures_the_drawdown():
    days = pd.bdate_range("2020-01-01", periods=600)
    r = pd.Series(0.001, index=days)
    r.iloc[100] = -0.5
    s = scorecard(r, pd.Series(0.0, index=days))
    assert s["MaxDD"] == pytest.approx(-0.5)
    assert s["Underwater"] == pytest.approx(500 / 252)       # never recovers: day 100 to the last day


def test_first_market_column_stops_at_the_first_table():
    text = " Value-Weight\n   Mkt High\n197501  12.50 1\n197502 -99.99 2\n197503  -1.00 3\n\n Local\n197501  99 9\n"
    out = _first_market_column(text)
    assert out.to_dict() == {pd.Timestamp("1975-01-31"): 0.125, pd.Timestamp("1975-03-31"): -0.01}
