"""Return forecasts: equal to a plain regression, never using later data, and turned into weights as described."""

import numpy as np
import pandas as pd
import pytest

from alpha_lab.ml.cv import ExpandingSplit
from alpha_lab.ml.evaluate import clark_west
from alpha_lab.ml.return_forecast import expanding_mean, forecast_weights, predictor_forecasts

MONTHS = pd.date_range("1990-01-31", periods=240, freq="ME")
RNG = np.random.default_rng(0)
X = pd.DataFrame(RNG.normal(size=(240, 2)), index=MONTHS, columns=["good", "noise"])
Y = 0.5 * X["good"] + pd.Series(RNG.normal(size=240), index=MONTHS)


@pytest.mark.parametrize("horizon", [1, 12])
def test_forecast_is_a_regression_on_labels_already_complete(horizon):
    t = 200
    known = slice(0, t - horizon + 1)
    slope, intercept = np.polyfit(X["good"].iloc[known], Y.iloc[known], 1)
    out = predictor_forecasts(X, Y, horizon=horizon)
    assert out["good"].iloc[t] == pytest.approx(intercept + slope * X["good"].iloc[t])
    assert expanding_mean(Y, horizon=horizon).iloc[t] == pytest.approx(Y.iloc[known].mean())


def test_missing_values_are_left_out():
    x = X.copy()
    x.iloc[:50, 0] = np.nan
    slope, intercept = np.polyfit(x["good"].iloc[50:200], Y.iloc[50:200], 1)
    assert predictor_forecasts(x, Y)["good"].iloc[200] == pytest.approx(intercept + slope * x["good"].iloc[200])


def test_later_data_does_not_change_a_forecast():
    full, y = predictor_forecasts(X, Y), Y.copy()
    y.iloc[180:] = 99.0                                       # labels from t = 180 on are not complete at t = 180
    pd.testing.assert_frame_equal(predictor_forecasts(X, y).iloc[:181], full.iloc[:181])


def test_clark_west_finds_the_real_predictor():
    f, base = predictor_forecasts(X, Y), expanding_mean(Y)
    assert clark_west(Y, f["good"], base) > 2.5
    assert clark_west(Y, f["noise"], base) < 2.0


def test_weights_follow_the_forecast():
    f = pd.DataFrame([[0.5 / np.sqrt(12), -1.0, 9.0, np.nan]], columns=list("ABCD"))
    vol = pd.DataFrame([[0.10, 0.10, 0.20, 0.10]], columns=list("ABCD"))
    assert forecast_weights(f, vol).iloc[0].tolist() == pytest.approx([1 / 3, 0.0, 1 / 3, 0.0])


def test_expanding_split_trains_only_on_the_past():
    folds = list(ExpandingSplit(100).split(MONTHS))
    assert len(folds) == 140
    assert all(f.train.max() < f.val.min() and len(f.val) == 1 for f in folds)
