"""Cross-asset signals point the right way, use no later data, and combine by average rank."""

import numpy as np
import pandas as pd
import pytest

from alpha_lab.features.cross_asset import carry, long_term_reversal, momentum, negative_skew
from alpha_lab.features.transforms import centered_rank
from alpha_lab.strategies.macro_composite import composite_tilt, composite_weights, macro_signals
from alpha_lab.strategies.macro_trend import risk_balanced_weights

CLASSES = {"equity": ["A", "B"], "rates": ["C"]}


def _panel(n: int = 1700):
    idx = pd.bdate_range("2010-01-01", periods=n)
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0.0002, [0.01, 0.02, 0.005], (n, 3)), index=idx, columns=["A", "B", "C"])
    dist = pd.DataFrame(0.0, index=idx, columns=r.columns)
    dist.iloc[::63] = [0.004, 0.010, 0.006]
    return 100 * (1 + r).cumprod(), dist, pd.Series(0.0001, index=idx)


def test_centered_rank():
    x = pd.DataFrame([[3.0, 1.0, 2.0], [5.0, np.nan, 1.0], [np.nan, np.nan, 7.0]])
    out = centered_rank(x)
    assert out.iloc[0].tolist() == [1.0, -1.0, 0.0]
    assert out.iloc[1, 0] == 1.0 and np.isnan(out.iloc[1, 1]) and out.iloc[1, 2] == -1.0
    assert out.iloc[2, 2] == 0.0


def test_carry_is_yield_over_cash_per_unit_of_volatility():
    prices, dist, cash = _panel()
    out = carry(prices, dist, cash).iloc[-1]
    vol = prices.pct_change().tail(252).std() * np.sqrt(252)
    assert out["B"] == pytest.approx((4 * 0.010 - 252 * 0.0001) / vol["B"])


def test_momentum_and_value_disagree_about_a_long_rise():
    prices, _, cash = _panel()
    up = prices.copy()
    up["A"] *= np.exp(np.linspace(0, 2, len(up)))
    assert momentum(up, cash).iloc[-1]["A"] > momentum(prices, cash).iloc[-1]["A"]
    assert long_term_reversal(up, cash).iloc[-1]["A"] < long_term_reversal(prices, cash).iloc[-1]["A"]


def test_momentum_skips_the_last_month():
    prices, _, cash = _panel()
    jump = prices.copy()
    jump.iloc[-10:, 0] *= 1.5
    vol = lambda p: p["A"].pct_change().tail(252).std()  # noqa: E731
    a, b = momentum(prices, cash).iloc[-1]["A"], momentum(jump, cash).iloc[-1]["A"]
    assert a * vol(prices) == pytest.approx(b * vol(jump))


def test_negative_skew_prefers_crash_risk():
    prices, _, _ = _panel()
    crash = prices.copy()
    crash.iloc[-50:, 0] *= 0.8
    assert negative_skew(crash).iloc[-1]["A"] > negative_skew(prices).iloc[-1]["A"]


def test_tilt_is_the_rank_of_the_average_rank_and_skips_missing_signals():
    one = pd.DataFrame([[1.0, 2.0, 3.0]], columns=list("ABC"))
    two = pd.DataFrame([[9.0, np.nan, 1.0]], columns=list("ABC"))
    # ranks: one = -1, 0, 1; two = 1, NaN, -1 -> averages all 0
    assert composite_tilt({"one": one, "two": two}).iloc[0].tolist() == [0.0, 0.0, 0.0]
    assert composite_tilt({"one": one}).iloc[0].tolist() == [-1.0, 0.0, 1.0]


def test_weights_use_no_later_data_and_stay_between_zero_and_twice_the_base():
    prices, dist, cash = _panel()
    full = composite_weights(prices, CLASSES, macro_signals(prices, dist, cash))
    base = risk_balanced_weights(prices, CLASSES)
    assert (full >= 0).all().all() and (full <= 2 * base + 1e-12).all().all()
    for t in (400, 1500):
        p, d, c = prices.iloc[: t + 1], dist.iloc[: t + 1], cash.iloc[: t + 1]
        past = composite_weights(p, CLASSES, macro_signals(p, d, c))
        pd.testing.assert_series_equal(past.iloc[-1], full.iloc[t])
