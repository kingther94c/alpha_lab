"""Forecast evaluation: does a model beat its naive baseline out of sample?

A forecast earns a backtest only after it does. Compare the model and the baseline on
the same out-of-sample points: per-observation losses with :func:`forecast_skill`
(squared error against a zero / historical-mean forecast for returns, QLIKE against EWMA
for variance, Brier against the base rate for a probability), or per-date scores where higher is better with :func:`forecast_edge`
(rank IC against a momentum rank).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.stats.tests import newey_west_tstat

Frame = pd.Series | pd.DataFrame


def qlike(realized_var: Frame, forecast_var: Frame) -> Frame:
    """QLIKE loss of a variance forecast, per observation: ``r/f - log(r/f) - 1``.

    Zero for a perfect forecast, positive otherwise. It ranks forecasts correctly even
    though realized variance is a noisy proxy for the true one (Patton, 2011), and it
    punishes under-forecasting more than over-forecasting — the costly side for sizing.
    """
    ratio = realized_var / forecast_var
    return ratio - np.log(ratio) - 1.0


def brier(outcome: Frame, probability: Frame) -> Frame:
    """Brier loss of a probability forecast, per observation: ``(p - outcome)^2``.

    ``outcome`` is 1 if the event happened, 0 if not, NaN if not yet known (the loss is
    then NaN). A constant forecast of the base rate ``b`` scores ``b * (1 - b)``.
    """
    return (probability - outcome) ** 2


def forecast_skill(
    loss: Frame, baseline_loss: Frame, *, lags: int | None = None, freq: str = "YE"
) -> dict[str, float]:
    """Compare a model's out-of-sample loss with a baseline's on the same points.

    ``loss`` and ``baseline_loss`` are per-observation losses indexed by decision time
    (wide frames are averaged across assets per date first, so correlated assets do not
    inflate the evidence). Only points where both exist are used.

    Returns
    -------
    ``loss`` / ``baseline_loss`` : mean losses.
    ``skill`` : ``1 - loss / baseline_loss``; positive means the model is better. With
        squared errors this is the out-of-sample R² against the baseline.
    ``dm_t`` : Diebold-Mariano statistic — the Newey-West t-stat of the loss
        difference (baseline minus model). Pass ``lags`` = label horizon - 1 when
        labels overlap.
    ``win_rate`` : share of ``freq`` periods in which the model's mean loss is lower.
    ``n`` : number of decision times compared.
    """
    both = loss.notna() & baseline_loss.notna()
    model, base = loss.where(both), baseline_loss.where(both)
    if isinstance(model, pd.DataFrame):
        model, base = model.mean(axis=1), base.mean(axis=1)
    model, base = model.dropna(), base.dropna()
    diff = base - model
    by_period = diff.groupby(pd.Grouper(freq=freq)).mean().dropna()
    return {
        "loss": float(model.mean()),
        "baseline_loss": float(base.mean()),
        "skill": float(1.0 - model.mean() / base.mean()),
        "dm_t": newey_west_tstat(diff, lags=lags),
        "win_rate": float((by_period > 0).mean()),
        "n": int(len(diff)),
    }


def forecast_edge(
    score: pd.Series, baseline_score: pd.Series, *, lags: int | None = None, freq: str = "YE"
) -> dict[str, float]:
    """Compare a model's per-date score with a baseline's, where higher is better.

    For scores such as the cross-sectional rank IC (:func:`alpha_lab.analytics.factor.ic_series`).
    Only dates where both exist are used.

    Returns
    -------
    ``score`` / ``baseline_score`` : mean scores.
    ``score_t`` : Newey-West t-stat of the model's own mean score — is it above zero?
    ``edge`` : mean of (model minus baseline).
    ``edge_t`` : Newey-West t-stat of that difference — is it above the baseline?
        Pass ``lags`` = label horizon - 1 (in rows) when labels overlap.
    ``win_rate`` : share of ``freq`` periods in which the model's mean score is higher.
    ``n`` : number of dates compared.
    """
    both = score.notna() & baseline_score.reindex(score.index).notna()
    model, base = score[both], baseline_score.reindex(score.index)[both]
    diff = model - base
    by_period = diff.groupby(pd.Grouper(freq=freq)).mean().dropna()
    return {
        "score": float(model.mean()),
        "score_t": newey_west_tstat(model, lags=lags),
        "baseline_score": float(base.mean()),
        "edge": float(diff.mean()),
        "edge_t": newey_west_tstat(diff, lags=lags),
        "win_rate": float((by_period > 0).mean()),
        "n": int(len(diff)),
    }


def clark_west(actual: pd.Series, forecast: pd.Series, baseline: pd.Series, *, lags: int | None = None) -> float:
    """Clark-West (2007) t-stat: does ``forecast`` beat the simpler ``baseline`` it nests?

    A larger model pays for estimating coefficients that may be zero, so its squared error is unfairly high; this adds back
    the squared gap between the two forecasts. One-sided: 1.28 is 10%, 1.65 is 5%. ``lags`` = label horizon - 1 if labels overlap.
    """
    x = pd.concat([actual, forecast, baseline], axis=1, keys=["y", "f", "b"]).dropna()
    gain = (x["y"] - x["b"]) ** 2 - (x["y"] - x["f"]) ** 2 + (x["b"] - x["f"]) ** 2
    return newey_west_tstat(gain, lags=lags)
