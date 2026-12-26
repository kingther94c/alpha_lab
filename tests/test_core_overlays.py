"""Overlay timing rules: right days, right direction, no later data. Plus the long-history inputs."""

import numpy as np
import pandas as pd
import pytest

from alpha_lab.data.loaders.french import _first_table
from alpha_lab.data.macro_panel import par_bond_returns
from alpha_lab.strategies import core_overlays as co

DAYS = pd.bdate_range("2010-01-01", "2014-12-31")


def _returns(seed=0, vol=0.01):
    return pd.Series(np.random.default_rng(seed).normal(0.0003, vol, len(DAYS)), index=DAYS)


def test_calm_market_adds_only_when_quiet():
    assert co.calm_market(_returns(vol=0.02)).dropna().max() == 0.0
    assert co.calm_market(_returns(vol=0.002)).dropna().min() == 0.5


def test_turn_of_month_is_earned_on_the_last_and_first_three_days():
    held = co.turn_of_month(DAYS).shift(1)            # the engine earns a day's decision on the next day
    march = held.loc["2013-02-27":"2013-03-07"]
    assert march[march > 0].index.strftime("%m-%d").tolist() == ["02-28", "03-01", "03-04", "03-05"]


def test_winter_is_earned_november_to_april():
    held = co.winter(DAYS).shift(1).iloc[1:]
    assert set(held[held > 0].index.month) == {11, 12, 1, 2, 3, 4}
    assert set(held[held == 0].index.month) == {5, 6, 7, 8, 9, 10}


def test_after_a_fall_waits_for_a_large_drop():
    r = _returns()
    r.iloc[500:505] = -0.02
    assert co.after_a_fall(r).iloc[504] == 0.5
    r.iloc[500:505] = 0.02
    assert co.after_a_fall(r).iloc[504] == 0.0


def test_variance_premium_and_steep_curve_compare_with_their_own_past():
    vix = pd.Series(np.r_[np.full(len(DAYS) - 1, 16.0), 40.0], index=DAYS)
    assert co.variance_premium(vix, _returns()).iloc[-1] == 0.5
    slope = pd.Series(np.r_[np.full(len(DAYS) - 1, 1.0), 2.0], index=DAYS)
    out = co.steep_curve(slope)
    assert out.iloc[-1] == 0.5 and out.iloc[-2] == 0.0 and np.isnan(out.iloc[100])


def test_rules_do_not_change_when_later_data_is_removed():
    r, other = _returns(), _returns(1)
    vix, slope = 16 + 100 * other, other.cumsum()
    for rule, args in ((co.calm_market, (r,)), (co.variance_premium, (vix, r)), (co.after_a_fall, (r,)), (co.steep_curve, (slope,))):
        full = rule(*args)
        assert rule(*(a.iloc[:1000] for a in args)).iloc[-1] == full.iloc[999]


def test_par_bond_returns():
    days = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    r = par_bond_returns(pd.Series([5.0, 5.0, 5.1], index=days), 10)
    assert r.iloc[1] == pytest.approx(0.05 / 365)
    assert r.iloc[2] == pytest.approx(-0.0077, abs=2e-4)        # duration near 7.8


def test_first_table_of_a_french_file():
    text = "Some text\n\n  Average Value Weighted Returns\n,A,BIG HiBM\n19630701,  1.00, -99.99\n19630702, -0.50,  0.25\n\nEqual\n,A,B\n19630701, 9, 9\n"
    out = _first_table(text)
    assert out.columns.tolist() == ["A", "BIG HiBM"] and len(out) == 2
    assert out.iloc[0, 0] == 0.01 and np.isnan(out.iloc[0, 1]) and out.iloc[1, 1] == 0.0025
