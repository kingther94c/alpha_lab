"""Timing rules for extra exposure on top of a core portfolio that is never sold.

Each returns the extra exposure (fraction of capital, zero or more) decided at the close of each day and
earned from the next day. Only trailing data is used; the two calendar rules use the exchange calendar,
which is known in advance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def calm_market(core_returns: pd.Series, *, target_vol: float = 0.12, window: int = 21, cap: float = 0.5) -> pd.Series:
    """More of the core when its volatility is low: target / volatility - 1, between 0 and ``cap``."""
    vol = core_returns.rolling(window).std() * np.sqrt(252)
    return (target_vol / vol - 1).clip(0.0, cap)


def variance_premium(vix: pd.Series, returns: pd.Series, *, window: int = 21, history: int = 756, size: float = 0.5) -> pd.Series:
    """Extra equity when implied minus realized variance is above its trailing median (well-paid insurance)."""
    premium = (vix / 100.0) ** 2 - returns.rolling(window).var() * 252
    typical = premium.rolling(history).median()
    return (size * (premium > typical)).where(typical.notna())


def turn_of_month(index: pd.DatetimeIndex, *, before: int = 1, after: int = 3, size: float = 0.5) -> pd.Series:
    """Extra equity over the last ``before`` and first ``after`` trading days of each month.

    ``index`` must run past the month-end concerned, or its last day is taken for one.
    """
    day = pd.Series(1, index=index)
    month = index.to_period("M")
    from_start = day.groupby(month).cumsum()
    from_end = day.groupby(month).transform("sum") - from_start + 1
    inside = (from_start <= after) | (from_end <= before)
    return size * inside.shift(-1, fill_value=False).astype(float)


def winter(index: pd.DatetimeIndex, *, first: int = 11, last: int = 4, size: float = 0.5) -> pd.Series:
    """Extra equity for returns earned from month ``first`` through month ``last`` (November to April)."""
    month = pd.Series(index.month, index=index).shift(-1).ffill()
    return size * ((month >= first) | (month <= last)).astype(float)


def after_a_fall(returns: pd.Series, *, days: int = 5, threshold: float = 1.0, vol_window: int = 63, size: float = 0.5) -> pd.Series:
    """Extra equity for a day after a ``days``-day fall larger than ``threshold`` standard deviations."""
    move = np.log1p(returns).rolling(days).sum()
    usual = returns.rolling(vol_window).std() * np.sqrt(days)
    return (size * (move < -threshold * usual)).where(usual.notna())


def steep_curve(slope: pd.Series, *, history: int = 2520, size: float = 0.5) -> pd.Series:
    """Extra bonds when the yield curve is steeper than its trailing median (at least a year of history)."""
    typical = slope.rolling(history, min_periods=252).median()
    return (size * (slope > typical)).where(typical.notna())
