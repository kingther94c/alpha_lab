"""Labels for forecasting: what a model is asked to predict.

A label at decision time ``t`` is built only from bars ``t+1 .. t+horizon``. Pass
``holdout=`` and every label whose window reaches into the PM holdout is NaN, so a
model fit before the holdout never sees a return from inside it.

Forward returns live in :func:`alpha_lab.data.align.forward_returns` and its
holdout-masked form :func:`alpha_lab.data.holdout.safe_forward_returns`.
"""

from __future__ import annotations

import pandas as pd

from alpha_lab.data.holdout import PMHoldout, mask_forward_labels

Frame = pd.Series | pd.DataFrame


def forward_realized_variance(
    returns: Frame, horizon: int, *, holdout: PMHoldout | None = None
) -> Frame:
    """Realized variance over the next ``horizon`` bars: the sum of squared returns.

    The value at ``t`` uses returns ``t+1 .. t+horizon`` and is NaN if any of them is
    missing. It is a variance over the whole window; annualized volatility is
    ``sqrt(value * periods_per_year / horizon)``.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    fwd = (returns ** 2).rolling(horizon, min_periods=horizon).sum().shift(-horizon)
    return fwd if holdout is None else mask_forward_labels(fwd, horizon, holdout)
