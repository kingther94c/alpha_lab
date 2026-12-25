import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from alpha_lab.ml.models import LogTarget


def test_log_target_predicts_the_mean_not_the_median():
    rs = np.random.RandomState(0)
    x = rs.randn(20_000, 1)
    y = np.exp(0.5 * x[:, 0] + rs.randn(20_000))            # log-normal noise: mean = median * e^0.5

    model = LogTarget(LinearRegression()).fit(x[:10_000], y[:10_000])
    pred = model.predict(x[10_000:])

    naive = np.exp(model.model_.predict(x[10_000:]))         # exp of the log forecast: the median
    assert abs(pred.mean() / y[10_000:].mean() - 1) < 0.05
    assert naive.mean() / y[10_000:].mean() < 0.70
    assert model.smear_ > 1.5


def test_log_target_is_a_cloneable_estimator():
    fresh = clone(LogTarget(LinearRegression(fit_intercept=False)))
    assert fresh.get_params()["regressor__fit_intercept"] is False
    assert not hasattr(fresh, "model_")
