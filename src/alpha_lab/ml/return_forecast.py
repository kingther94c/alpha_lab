"""Forecasting returns with many weak predictors, one period ahead, always out of sample.

The label at decision time ``t`` is the return earned after ``t``. A forecast at ``t`` is estimated from labels that were
complete by ``t``. One regression per predictor and then the plain average of their forecasts is hard to beat for returns (Rapach,
Strauss and Zhou 2010): each regression is noisy, and the average is not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_TRAIN = 120                 # months


def expanding_mean(label: pd.Series, *, min_train: int = MIN_TRAIN, horizon: int = 1) -> pd.Series:
    """The average label known so far: the forecast of someone who believes nothing predicts returns."""
    return label.shift(horizon).expanding(min_train).mean()


def predictor_forecasts(
    predictors: pd.DataFrame, label: pd.Series, *, min_train: int = MIN_TRAIN, horizon: int = 1
) -> pd.DataFrame:
    """Out-of-sample forecast of ``label`` from each predictor alone, by a regression on all complete pairs so far."""
    x = predictors.where(label.notna(), axis=0)
    y = pd.DataFrame({c: label.where(predictors[c].notna()) for c in predictors})
    n, sx, sy, sxy, sxx = (z.cumsum().shift(horizon) for z in (y.notna().astype(float), x.fillna(0.0), y.fillna(0.0),
                                                                (x * y).fillna(0.0), (x**2).where(y.notna()).fillna(0.0)))
    slope = (n * sxy - sx * sy) / (n * sxx - sx**2)
    return (sy / n + slope * (predictors - sx / n)).where(n >= min_train)


def forecast_weights(
    forecast: pd.DataFrame, vol: pd.DataFrame, *, target_vol: float = 0.10, full_at: float = 0.5, cap: float = 2.0, max_leverage: float = 2.0
) -> pd.DataFrame:
    """Long-only weights that grow with the forecast.

    ``forecast`` is next month's return over cash in units of monthly volatility, so times sqrt(12) it is a Sharpe ratio. An asset has
    ``target_vol`` when that ratio is ``full_at``, nothing when it is negative, and at most ``cap`` times. Capital is split
    equally over the assets with a forecast; the rest is cash.
    """
    size = (forecast * np.sqrt(12) / full_at).clip(0.0, cap) * (target_vol / vol).clip(upper=max_leverage)
    live = forecast.notna() & vol.notna()
    return size.where(live, 0.0).div(live.sum(axis=1).clip(lower=1), axis=0)
