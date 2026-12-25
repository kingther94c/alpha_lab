import numpy as np
import pandas as pd
import pytest

from alpha_lab.ml.evaluate import brier, forecast_edge, forecast_skill, qlike


def test_qlike_is_zero_when_right_and_harsher_on_under_forecasts():
    assert qlike(pd.Series([0.04]), pd.Series([0.04])).iloc[0] == pytest.approx(0.0)
    under = qlike(pd.Series([0.04]), pd.Series([0.02])).iloc[0]     # forecast half the truth
    over = qlike(pd.Series([0.04]), pd.Series([0.08])).iloc[0]      # forecast double the truth
    assert under > over > 0


def test_forecast_skill_of_a_better_and_an_identical_forecast():
    idx = pd.date_range("2018-01-01", periods=1000, freq="D")
    rs = np.random.RandomState(0)
    base = pd.Series(1.0 + 0.2 * rs.rand(1000), index=idx)
    better = base * 0.8 + 0.02 * rs.randn(1000)

    out = forecast_skill(better, base, lags=5)
    assert out["skill"] == pytest.approx(1 - better.mean() / base.mean())
    assert 0.15 < out["skill"] < 0.25
    assert out["dm_t"] > 5 and out["win_rate"] == 1.0 and out["n"] == 1000

    same = forecast_skill(base, base)
    assert same["skill"] == 0.0 and same["win_rate"] == 0.0


def test_forecast_skill_uses_only_common_points_and_averages_across_assets():
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    model = pd.DataFrame({"a": [1.0, 1.0, np.nan, 1.0], "b": [3.0, 1.0, 1.0, 1.0]}, index=idx)
    base = pd.DataFrame({"a": [2.0, 2.0, 2.0, np.nan], "b": [2.0, 2.0, 2.0, 2.0]}, index=idx)

    out = forecast_skill(model, base, freq="D")

    # Per-date means over the cells both have: model [2, 1, 1, 1], baseline [2, 2, 2, 2].
    assert out["loss"] == pytest.approx(1.25) and out["baseline_loss"] == pytest.approx(2.0)
    assert out["win_rate"] == pytest.approx(0.75) and out["n"] == 4


def test_forecast_edge_measures_the_model_against_zero_and_against_the_baseline():
    idx = pd.date_range("2015-01-31", periods=96, freq="ME")
    rs = np.random.RandomState(1)
    base = pd.Series(0.02 + 0.10 * rs.randn(96), index=idx)
    model = base + 0.05 + 0.02 * rs.randn(96)
    model.iloc[:3] = np.nan                                  # not yet forecast: dropped from both

    out = forecast_edge(model, base, lags=1)
    assert out["n"] == 93
    assert out["edge"] == pytest.approx((model - base).mean())
    assert out["score"] == pytest.approx(model.mean())
    assert out["baseline_score"] == pytest.approx(base.iloc[3:].mean())
    assert out["edge_t"] > 10 and out["score_t"] > 2 and out["win_rate"] == 1.0

    worse = forecast_edge(base - 0.05, base)
    assert worse["edge"] == pytest.approx(-0.05) and worse["win_rate"] == 0.0


def test_brier_of_sure_right_sure_wrong_and_the_base_rate():
    y = pd.Series([1.0, 0.0, 1.0, np.nan])
    assert brier(y, pd.Series([1.0, 0.0, 0.0, 0.5])).iloc[:3].tolist() == [0.0, 0.0, 1.0]
    assert np.isnan(brier(y, pd.Series([1.0, 0.0, 0.0, 0.5])).iloc[3])       # outcome not known yet
    rs = np.random.RandomState(0)
    event = pd.Series((rs.rand(20_000) < 0.2).astype(float))
    assert brier(event, 0.2).mean() == pytest.approx(0.2 * 0.8, abs=0.005)
