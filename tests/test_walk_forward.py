import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from alpha_lab.ml.cv import WalkForwardSplit
from alpha_lab.ml.walk_forward import walk_forward_predict

DAYS = pd.date_range("2020-01-01", periods=400, freq="D")
SPLITTER = WalkForwardSplit(train_size="120D", val_size="30D", step="30D")


class LastTrainingDay:
    """Predicts the ordinal of the last day it was trained on."""

    def fit(self, X, y):
        self.last_ = X.index.get_level_values(0).max().toordinal()
        return self

    def predict(self, X):
        return np.full(len(X), self.last_)


def _features(seed=0, index=DAYS):
    rs = np.random.RandomState(seed)
    X = pd.DataFrame({"x1": rs.normal(size=len(index)), "x2": rs.normal(size=len(index))},
                     index=index)
    y = (2.0 * X["x1"] - X["x2"] + 0.1 * rs.normal(size=len(index))).rename("y")
    return X, y


def test_every_prediction_comes_from_a_model_trained_before_it_minus_the_purge():
    X, y = _features()
    for purge in (0, 5):
        last_train = walk_forward_predict(X, y, LastTrainingDay, SPLITTER, purge=purge).dropna()
        gap = pd.Series(last_train.index.map(pd.Timestamp.toordinal), index=last_train.index)
        assert ((gap - last_train) > purge).all()
    assert last_train.index.min() == DAYS[120]          # nothing predicted inside the first fold
    assert last_train.index.is_unique


def test_predictions_do_not_change_when_later_data_is_removed():
    X, y = _features()
    full = walk_forward_predict(X, y, LinearRegression, SPLITTER, purge=3)
    cut = walk_forward_predict(X.iloc[:300], y.iloc[:300], LinearRegression, SPLITTER, purge=3)
    assert cut.notna().sum() > 100
    pd.testing.assert_series_equal(cut.dropna(), full.loc[cut.dropna().index])


def test_it_learns_and_skips_rows_it_cannot_use():
    X, y = _features()
    X.iloc[200, 0] = np.nan          # a row with a missing feature is never predicted
    y.iloc[50] = np.nan              # a row with a missing label is simply not trained on
    pred = walk_forward_predict(X, y, LinearRegression, SPLITTER)
    assert np.isnan(pred.iloc[200]) and pred.iloc[201:230].notna().all()
    assert pred.corr(y) > 0.99


def test_pooled_panel_fits_one_model_across_assets():
    frames = {}
    for i, asset in enumerate(["A", "B", "C"]):
        frames[asset] = pd.concat(_features(seed=i), axis=1)
    panel = pd.concat(frames, names=["asset", "time"]).swaplevel().sort_index()

    pred = walk_forward_predict(panel[["x1", "x2"]], panel["y"], LastTrainingDay, SPLITTER)
    wide = pred.unstack()

    assert list(wide.columns) == ["A", "B", "C"]
    assert wide.dropna().index.min() == DAYS[120]
    assert (wide.dropna().nunique(axis=1) == 1).all()      # same model for every asset on a day


def test_proba_returns_the_probability_of_class_one():
    X, y = _features()
    up = (y > 0).astype(int)
    p = walk_forward_predict(X, up, lambda: LogisticRegression(), SPLITTER, proba=True).dropna()
    assert p.between(0, 1).all()
    assert ((p > 0.5).astype(int) == up.loc[p.index]).mean() > 0.9


def test_a_purge_longer_than_the_training_fold_leaves_nothing_to_train_on():
    X, y = _features()
    splitter = WalkForwardSplit(train_size="10D", val_size="5D", step="5D", mode="rolling")
    assert walk_forward_predict(X, y, LastTrainingDay, splitter, purge=15).isna().all()
