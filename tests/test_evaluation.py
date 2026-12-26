"""Books are charged correctly: cash, borrowing, shorts; and the market is really taken out."""

import numpy as np
import pandas as pd
import pytest

from alpha_lab.backtest.evaluation import alpha, at_vol, by_era, excess_returns, report
from alpha_lab.features.market_neutral import residual_returns, rolling_beta
from alpha_lab.ml.return_forecast import panel_forecast, stack_panel
from alpha_lab.portfolio.neutral import neutral_weights

DAYS = pd.bdate_range("2000-01-03", periods=1500)
CASH = pd.Series(0.0001, index=DAYS)
RNG = np.random.default_rng(0)


def _flat(**weights):
    prices = pd.DataFrame({k: 1.0 for k in weights}, index=DAYS)
    return pd.DataFrame(weights, index=DAYS), prices


def test_cash_borrowing_and_shorts_are_charged():
    w, p = _flat(A=1.0, B=0.0)
    assert excess_returns(w, p, CASH, bps=0).iloc[5] == pytest.approx(-0.0001)                      # fully invested in a flat asset
    w, p = _flat(A=1.0, B=-1.0)
    assert excess_returns(w, p, CASH, bps=0).iloc[5] == pytest.approx(0.0)                          # interest on the short pays the long
    assert excess_returns(w, p, CASH, bps=0, short_fee=0.0252).iloc[5] == pytest.approx(-0.0001)
    w, p = _flat(A=1.5, B=0.0)
    assert excess_returns(w, p, CASH, bps=0, borrow_spread=0.0252).iloc[5] == pytest.approx(-0.00015 - 0.00005)


def test_eras_and_report():
    x = pd.DataFrame({"A": 1 + RNG.normal(0.0005, 0.01, len(DAYS))}, index=DAYS).cumprod()
    eras = {"a": (slice("2000", "2002"), 1.0), "b": (slice("2003", None), 5.0)}
    book = by_era(pd.DataFrame({"A": 1.0}, index=DAYS), x, CASH, eras)
    assert book["a"].index[-1].year == 2002 and book["b"].index[0].year == 2003
    out = report(book, book)
    assert out["difference"] == pytest.approx(0.0) and set(eras) <= set(out)
    assert at_vol(book["a"]).std() * np.sqrt(252) == pytest.approx(0.10)


def test_alpha_recovers_beta():
    y = pd.Series(RNG.normal(0, 0.01, len(DAYS)), index=DAYS)
    out = alpha(0.5 * y + 0.0002, y)
    assert out["beta"] == pytest.approx(0.5, abs=0.02) and out["alpha/yr"] == pytest.approx(0.05, abs=0.005)


def _market_panel(n=12):
    market = pd.Series(RNG.normal(0.0004, 0.01, len(DAYS)), index=DAYS)
    betas = np.linspace(0.4, 1.6, n)
    noise = RNG.normal(0, 0.005, (len(DAYS), n))
    return pd.DataFrame(np.outer(market, betas) + noise, index=DAYS, columns=[f"a{i}" for i in range(n)]), market, betas


def test_beta_and_residual():
    r, market, betas = _market_panel()
    beta = rolling_beta(r, market, shrink=0.0)
    assert np.allclose(beta.iloc[-1], betas, atol=0.12)
    left = residual_returns(r, market, beta).iloc[300:]
    assert left.corrwith(market.iloc[300:]).abs().max() < 0.12
    cut = rolling_beta(r.iloc[:800], market.iloc[:800], shrink=0.0)
    pd.testing.assert_series_equal(cut.iloc[-1], beta.iloc[799])


def test_neutral_weights_have_no_net_and_no_beta():
    beta = pd.DataFrame([np.linspace(0.4, 1.6, 10)] * 2)
    vol = pd.DataFrame([np.linspace(0.1, 0.4, 10)] * 2)
    score = pd.DataFrame(RNG.normal(size=(2, 10)))
    score.iloc[0, 3] = np.nan
    w = neutral_weights(score, beta, vol)
    assert np.allclose(w.sum(axis=1), 0) and np.allclose((w * beta).sum(axis=1), 0)
    assert np.allclose(w.abs().sum(axis=1), 2.0) and w.iloc[0, 3] == 0.0
    assert w.iloc[1].corr(score.iloc[1]) > 0.5
    assert (neutral_weights(beta, beta, vol) .abs() < 2).all().all()


def test_panel_forecast_learns_the_good_signal_without_later_data():
    months = pd.date_range("1990-01-31", periods=200, freq="ME")
    good, noise, e = (pd.DataFrame(RNG.normal(size=(200, 30)), index=months) for _ in range(3))
    label = 0.3 * good + e
    f = panel_forecast({"good": good, "noise": noise}, label)
    assert f.iloc[:120].isna().all().all()
    assert f.iloc[150].corr(good.iloc[150]) > 0.95
    changed = label.copy()
    changed.iloc[150:] = 9.0
    pd.testing.assert_frame_equal(panel_forecast({"good": good, "noise": noise}, changed).iloc[:151], f.iloc[:151])
    x, y = stack_panel({"good": good, "noise": noise}, label)
    assert x.loc[(months[3], 7), "good"] == good.iloc[3, 7] and y.loc[(months[3], 7)] == label.iloc[3, 7]


def test_industry_momentum_buys_what_beat_its_beta():
    from alpha_lab.strategies.industry_momentum import industry_momentum_weights

    r, market, _ = _market_panel()
    drift = np.tile([0.001, -0.001, -0.001, 0.001], 3)         # unrelated to beta: a view that a neutral book can hold
    r = r + drift
    w, beta = industry_momentum_weights(r, market)
    assert w.iloc[-1][drift > 0].min() > 0 > w.iloc[-1][drift < 0].max()
    assert abs((w * beta).sum(axis=1)).max() < 1e-9
    cut, _ = industry_momentum_weights(r.loc[:"2004-06-30"], market.loc[:"2004-06-30"])
    pd.testing.assert_series_equal(cut.iloc[-1], w.loc[cut.index[-1]])
