"""Small model wrappers for the forecast layer."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone


class LogTarget(BaseEstimator, RegressorMixin):
    """Fit ``regressor`` on ``log(y)``; predict ``y`` on its own scale, without the bias.

    For positive, right-skewed targets such as variance. ``exp`` of a log-scale forecast
    is the median, not the mean, so it under-forecasts; the prediction is multiplied by
    Duan's smearing factor — the mean of ``exp(residual)`` on the training fold.
    """

    def __init__(self, regressor):
        self.regressor = regressor

    def fit(self, X, y):
        log_y = np.log(np.asarray(y))
        self.model_ = clone(self.regressor).fit(X, log_y)
        self.smear_ = float(np.mean(np.exp(log_y - self.model_.predict(X))))
        return self

    def predict(self, X):
        return np.exp(self.model_.predict(X)) * self.smear_
