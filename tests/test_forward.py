"""The forward record cannot look back, is only appended to, and its rules stay frozen."""

import numpy as np
import pandas as pd
import pytest

from alpha_lab.backtest import forward as fw

NOW = pd.Timestamp("2015-07-01 03:23", tz="UTC")


def _world(end="2015-09-30"):
    days = pd.bdate_range("2010-01-04", "2015-09-30")
    rng = np.random.default_rng(7)
    market = rng.normal(0.0003, 0.01, len(days))
    noise = rng.normal(0.0001, 0.008, (len(days), len(fw.ASSETS)))
    prices = pd.DataFrame(100 * np.cumprod(1 + market[:, None] * np.linspace(0.3, 1.5, len(fw.ASSETS)) + noise, axis=0), index=days, columns=list(fw.ASSETS))
    return prices.loc[:end], pd.Series(0.00005, index=days).loc[:end]


def test_decisions_use_only_the_finished_month():
    full, cash = _world()
    cut, cut_cash = _world("2015-06-30")
    a, b = fw.decide(full, cash, now=NOW, code="x"), fw.decide(cut, cut_cash, now=NOW, code="x")
    pd.testing.assert_frame_equal(a, b)
    assert set(a["asof"]) == {"2015-06-30"} and set(a["rule"]) == set(fw.RULES)
    assert np.allclose(a.groupby("rule")["weight"].sum(), 1.0, atol=1e-5)
    with pytest.raises(ValueError, match="stop at"):
        fw.decide(*_world("2015-06-20"), now=NOW, code="x")


def test_ledger_is_append_only(tmp_path):
    path = tmp_path / "f" / "ledger.csv"
    rows = fw.decide(*_world(), now=NOW, code="x")
    assert fw.append(path, rows) == len(fw.RULES)
    before = path.read_bytes()
    assert fw.append(path, rows.assign(weight=9.0)) == 0 and path.read_bytes() == before
    later = fw.decide(*_world(), now=NOW + pd.DateOffset(months=1), code="y")
    fw.append(path, later)
    assert path.read_bytes().startswith(before) and fw.read_ledger(path)["asof"].nunique() == 2


def test_a_decision_earns_only_after_the_first_close_following_it():
    prices, cash = _world()
    on_time, late = fw.decide(prices, cash, now=NOW, code="x"), fw.decide(prices, cash, now=NOW + pd.Timedelta(days=13, hours=18), code="x")
    assert fw.live_weights(on_time, "80/20", prices.index).index[0] == pd.Timestamp("2015-07-01")          # 23:23 in New York the evening before
    assert fw.live_weights(late, "80/20", prices.index).index[0] == pd.Timestamp("2015-07-15")             # 17:23 on the 14th: that close is gone
    r = fw.forward_returns(on_time, prices, cash)["80/20"]
    assert r.index[0] == pd.Timestamp("2015-07-02")
    day = prices[["SPY", "TLT"]].pct_change().loc["2015-07-02"]
    assert r.iloc[0] == pytest.approx(0.8 * day["SPY"] + 0.2 * day["TLT"] - 0.00005 - 0.0005)              # cash and 5 bp to buy in
    waiting = fw.forward_returns(on_time, prices.loc[:"2015-06-30"], cash.loc[:"2015-06-30"])
    assert all(x.empty for x in waiting.values()) and fw.summary(waiting)["days"].eq(0).all()


# Sum over assets of weight times position in ASSETS. If this fails, a frozen rule has changed: restore it and add a new rule instead.
FROZEN = {
    "60/40": 26.4,
    "80/20": 26.2,
    "80/20 + half combined": 30.5887,
    "always held": 6.6418,
    "combined": 8.7774,
    "industry momentum": 0.547,
}


def test_rules_are_frozen():
    rows = fw.decide(*_world(), now=NOW, code="x")
    place = {a: i + 1 for i, a in enumerate(fw.ASSETS)}
    risky = rows[rows["asset"] != "CASH"]
    seen = (risky["weight"] * risky["asset"].map(place)).groupby(risky["rule"]).sum()
    assert seen.to_dict() == pytest.approx(FROZEN, abs=1e-3)
