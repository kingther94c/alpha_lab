import numpy as np
import pandas as pd
import pytest

from alpha_lab.analytics.returns import (
    cumulative_returns,
    drawdown,
    log_returns,
    pool_at_vol,
    simple_returns,
)


def test_simple_returns_basic():
    s = pd.Series([100.0, 110.0, 99.0])
    r = simple_returns(s)
    assert np.isnan(r.iloc[0])
    assert r.iloc[1] == pytest.approx(0.1)
    assert r.iloc[2] == pytest.approx(-0.1)


def test_log_returns_matches_exp_identity():
    s = pd.Series([100.0, 110.0, 99.0])
    lr = log_returns(s).dropna()
    assert float(np.exp(lr.sum())) == pytest.approx(s.iloc[-1] / s.iloc[0])


def test_cumulative_returns_and_drawdown():
    r = pd.Series([0.0, 0.1, -0.1, 0.05])
    wealth = cumulative_returns(r)
    assert wealth.iloc[-1] == pytest.approx((1 + 0.1) * (1 - 0.1) * (1 + 0.05))
    dd = drawdown(r)
    assert dd.max() == pytest.approx(0.0)
    assert dd.min() < 0


def test_pool_at_vol_gives_each_part_the_same_risk_and_keeps_order():
    calm, wild = pd.Series([0.01, -0.01, 0.02], index=[0, 1, 2]), pd.Series([0.1, -0.3, 0.2], index=[3, 4, 5])
    out = pool_at_vol([calm, wild], target_vol=0.10)
    assert out.index.tolist() == [0, 1, 2, 3, 4, 5]
    assert out.iloc[:3].std() * np.sqrt(252) == pytest.approx(0.10)
    assert out.iloc[3:].std() * np.sqrt(252) == pytest.approx(0.10)
