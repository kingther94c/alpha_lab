"""Labels for forecasting: what a model is asked to predict.

A label at decision time ``t`` is built only from bars ``t+1 .. t+horizon``. Pass
``holdout=`` and every label whose window reaches into the PM holdout is NaN, so a
model fit before the holdout never sees a return from inside it.

The strict rule here — NaN unless every bar of the window is present — is what
separates :func:`forward_return` from :func:`alpha_lab.data.align.forward_returns`,
which treats a missing return as zero.
"""

from __future__ import annotations

import pandas as pd

from alpha_lab.data.align import forward_returns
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


def forward_return(returns: Frame, horizon: int, *, holdout: PMHoldout | None = None) -> Frame:
    """Compounded simple return over the next ``horizon`` bars.

    The value at ``t`` uses returns ``t+1 .. t+horizon`` and is NaN if any of them is
    missing — before an asset's first bar, across a gap, in the last ``horizon`` rows.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    complete = returns.notna().rolling(horizon, min_periods=horizon).sum().shift(-horizon) == horizon
    fwd = forward_returns(returns, horizon).where(complete)
    return fwd if holdout is None else mask_forward_labels(fwd, horizon, holdout)


def forward_return_rank(
    returns: pd.DataFrame, horizon: int, *, holdout: PMHoldout | None = None
) -> pd.DataFrame:
    """Cross-sectional rank of the forward return, centred on zero and within ±0.5.

    The label for a ranking model: which assets do better than the others over the next
    ``horizon`` bars, whatever the market as a whole does. Ranked among the assets that
    have a forward return on that date.
    """
    fwd = forward_return(returns, horizon, holdout=holdout)
    n = fwd.notna().sum(axis=1)
    return fwd.rank(axis=1).sub((n + 1) / 2, axis=0).div(n.where(n > 0), axis=0)


def forward_max_drawdown(
    returns: Frame, horizon: int, *, holdout: PMHoldout | None = None
) -> Frame:
    """Worst cumulative return reached within the next ``horizon`` bars, from the close of ``t``.

    ``min over k = 1..horizon`` of the compounded return ``t+1 .. t+k``: about -0.05 means
    a 5% loss from today's close was on the books at some close in the window. It can be
    positive, when every close in the window is above today's. NaN unless the whole window
    is present. Threshold it for a "stress ahead" label.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    complete = returns.notna().rolling(horizon, min_periods=horizon).sum().shift(-horizon) == horizon
    wealth = (1 + returns.fillna(0)).cumprod()
    fwd = (wealth.rolling(horizon, min_periods=horizon).min().shift(-horizon) / wealth - 1).where(complete)
    return fwd if holdout is None else mask_forward_labels(fwd, horizon, holdout)
