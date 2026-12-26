"""Macro state: release timing, direction of the indicators, and no use of later data."""

import numpy as np
import pandas as pd
import pytest

from alpha_lab.strategies.macro_state import (
    REACTION,
    as_released,
    macro_indicators,
    macro_state_score,
)


def _fred() -> pd.DataFrame:
    days = pd.bdate_range("2000-01-03", "2005-12-30")
    months = pd.date_range("2000-01-01", "2005-12-01", freq="MS")
    rng = np.random.default_rng(0)
    out = pd.DataFrame(index=days.union(months), columns=["UNRATENSA", "CPIAUCNS", "DGS2", "BAA10Y"], dtype=float)
    out.loc[months, "UNRATENSA"] = 5 + np.cumsum(rng.normal(0, 0.2, len(months)))
    out.loc[months, "CPIAUCNS"] = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.003, len(months))))
    out.loc[days, "DGS2"] = 4 + np.cumsum(rng.normal(0, 0.05, len(days)))
    out.loc[days, "BAA10Y"] = 2 + np.cumsum(rng.normal(0, 0.02, len(days)))
    return out


def test_a_monthly_number_is_used_from_the_25th_of_the_next_month():
    monthly = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2005-01-01", "2005-02-01", "2005-03-01"]))
    out = as_released(monthly, pd.bdate_range("2005-02-01", "2005-06-10"))
    assert np.isnan(out["2005-02-24"]) and out["2005-02-25"] == 1.0
    assert out["2005-03-24"] == 1.0 and out["2005-03-25"] == 2.0
    assert out["2005-04-22"] == 2.0 and out["2005-04-25"] == 3.0
    assert out["2005-06-10"] == 3.0


def test_indicator_directions():
    fred = _fred()
    days = pd.bdate_range("2003-01-01", "2005-12-30")
    days_all = pd.bdate_range("2000-01-03", "2005-12-30")
    out = macro_indicators(fred, days_all).loc[days]
    at = pd.Timestamp("2004-12-31")
    u = fred["UNRATENSA"].dropna()
    assert out.loc[at, "growth"] == np.sign(u["2003-11-01"] - u["2004-11-01"])
    spread = fred["BAA10Y"].dropna()
    assert out.loc[at, "credit"] == np.sign(spread.iloc[spread.index.get_loc(at) - 253] - spread.iloc[spread.index.get_loc(at) - 1])


def test_score_is_the_average_reaction():
    now = pd.DataFrame({"growth": [1.0], "inflation": [1.0], "policy": [1.0], "credit": [1.0]})
    score = macro_state_score(now).iloc[0]
    assert score["TLT"] == pytest.approx(-1.0)          # everything against long bonds
    assert score["DBC"] == pytest.approx(0.5)
    pd.testing.assert_series_equal(macro_state_score(-now).iloc[0], -score)
    assert set(np.unique(REACTION)) == {-1, 1}


def test_scores_do_not_change_when_later_data_is_removed():
    fred, days = _fred(), pd.bdate_range("2000-01-03", "2005-12-30")
    full = macro_state_score(macro_indicators(fred, days))
    for t in ("2004-04-30", "2005-02-16"):
        day = pd.Timestamp(t)
        # what had been published by then: daily yields to the day before, monthly data to the month before
        seen = fred.loc[:day].copy()
        seen.loc[day, ["DGS2", "BAA10Y"]] = np.nan
        seen.loc[seen.index >= day.replace(day=1), ["UNRATENSA", "CPIAUCNS"]] = np.nan
        past = macro_state_score(macro_indicators(seen, days[days <= day]))
        pd.testing.assert_series_equal(past.iloc[-1], full.loc[day])
