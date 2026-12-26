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


def stack_panel(signals: dict[str, pd.DataFrame], label: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Signals and label as one row per (date, asset), the shape :func:`alpha_lab.ml.walk_forward.walk_forward_predict` takes."""
    x = pd.concat({k: s.stack(future_stack=True) for k, s in signals.items()}, axis=1)
    return x, label.stack(future_stack=True).reindex(x.index).rename("label")


def panel_slopes(signals: dict[str, pd.DataFrame], label: pd.DataFrame, *, min_assets: int = 10) -> pd.DataFrame:
    """Fama-MacBeth: per date, the slopes of a cross-sectional regression of the label on all signals together.

    A row at ``t`` needs the label of ``t``, so it is only known one period later. Signals should be ranks or z-scores per date;
    a missing one counts as average (zero).
    """
    names = list(signals)
    x = np.stack([signals[k].reindex(index=label.index, columns=label.columns).to_numpy(float) for k in names], axis=2)
    y = label.to_numpy(float)
    out = np.full((len(y), len(names)), np.nan)
    for t in range(len(y)):
        ok = np.isfinite(y[t]) & np.isfinite(x[t]).any(axis=1)
        if ok.sum() < max(min_assets, len(names) + 2):
            continue
        design = np.column_stack([np.ones(ok.sum()), np.nan_to_num(x[t, ok])])
        used = design.std(axis=0) > 0
        used[0] = True
        slopes = np.zeros(design.shape[1])
        slopes[used] = np.linalg.lstsq(design[:, used], y[t, ok], rcond=None)[0]
        out[t] = np.where(used[1:], slopes[1:], np.nan)
    return pd.DataFrame(out, index=label.index, columns=names)


def panel_forecast(signals: dict[str, pd.DataFrame], label: pd.DataFrame, *, min_train: int = MIN_TRAIN) -> pd.DataFrame:
    """Forecast which assets will do better: today's signals times the average slope of all completed periods."""
    slopes = panel_slopes(signals, label).shift(1).expanding(min_train).mean()
    parts = [signals[k].reindex(index=label.index, columns=label.columns).fillna(0.0).mul(slopes[k].fillna(0.0), axis=0) for k in signals]
    known = pd.concat({k: s.reindex(index=label.index, columns=label.columns).notna() for k, s in signals.items()}).groupby(level=1).any()
    return sum(parts).where(known.reindex(label.index)).where(slopes.notna().any(axis=1), axis=0)
