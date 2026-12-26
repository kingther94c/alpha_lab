"""Multi-asset trend: risk shares, the trend signal, and no use of later data."""

import numpy as np
import pandas as pd
import pytest

from alpha_lab.stats.tests import sharpe_difference
from alpha_lab.strategies.macro_trend import macro_trend_weights, risk_balanced_weights, trend_score

CLASSES = {"equity": ["A", "B"], "rates": ["C"]}


def _panel(n: int = 600) -> tuple[pd.DataFrame, pd.Series]:
    idx = pd.bdate_range("2015-01-01", periods=n)
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0.0002, [0.01, 0.02, 0.005], (n, 3)), index=idx, columns=["A", "B", "C"])
    return 100 * (1 + r).cumprod(), pd.Series(0.0001, index=idx)


def test_each_class_gets_the_same_risk_share():
    prices, _ = _panel()
    w = risk_balanced_weights(prices, CLASSES, max_leverage=100.0).iloc[-1]
    vol = prices.pct_change().tail(63).std() * np.sqrt(252)
    assert (w * vol).to_dict() == pytest.approx({"A": 0.025, "B": 0.025, "C": 0.05})


def test_shares_are_split_over_live_assets_only():
    prices, _ = _panel()
    prices.loc[prices.index[:400], "C"] = np.nan          # C has under 252 days of history throughout
    prices.loc[prices.index[:300], "B"] = np.nan          # B joins at day 552
    w = risk_balanced_weights(prices, CLASSES, max_leverage=100.0)
    risk = w * prices.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252)
    assert risk.iloc[500].fillna(0).to_dict() == pytest.approx({"A": 0.10, "B": 0.0, "C": 0.0})
    assert risk.iloc[560].fillna(0).to_dict() == pytest.approx({"A": 0.05, "B": 0.05, "C": 0.0})


def test_trend_is_measured_against_cash_and_blended():
    idx = pd.bdate_range("2015-01-01", periods=300)
    cash = pd.Series(0.0002, index=idx)
    t = np.arange(300)
    slow = 100 * 1.0001**t                                # rises, but by less than cash
    turned = 100 * np.where(t < 236, 1.001**t, 1.001**236 * 0.9995 ** (t - 236))   # down for 63 days
    score = trend_score(pd.DataFrame({"slow": slow, "turned": turned}, index=idx), cash).iloc[-1]
    assert score["slow"] == pytest.approx(-1.0)
    assert score["turned"] == pytest.approx(1 / 3)        # 3m down, 6m and 12m up


def test_long_flat_and_long_short_scale_the_same_mix():
    prices, cash = _panel()
    base = risk_balanced_weights(prices, CLASSES).iloc[-1]
    score = trend_score(prices, cash).iloc[-1]
    pd.testing.assert_series_equal(macro_trend_weights(prices, cash, CLASSES).iloc[-1], base * (score + 1) / 2)
    pd.testing.assert_series_equal(
        macro_trend_weights(prices, cash, CLASSES, long_short=True).iloc[-1], base * score)


def test_weights_do_not_change_when_later_data_is_removed():
    prices, cash = _panel()
    full = macro_trend_weights(prices, cash, CLASSES)
    for t in (300, 450):
        past = macro_trend_weights(prices.iloc[: t + 1], cash.iloc[: t + 1], CLASSES)
        pd.testing.assert_series_equal(past.iloc[-1], full.iloc[t])


def test_sharpe_difference_ignores_leverage():
    prices, _ = _panel()
    r = prices["A"].pct_change().dropna()
    same = sharpe_difference(3 * r, r)
    assert same["diff"] == pytest.approx(0.0) and same["excess"] == pytest.approx(0.0)
    better = sharpe_difference(2 * (r + 0.001), r)
    assert better["diff"] == pytest.approx(0.001 / r.std() * np.sqrt(252)) and better["t"] > 2
