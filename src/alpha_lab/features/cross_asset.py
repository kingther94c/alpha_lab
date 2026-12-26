"""Price-based signals comparable across asset classes, each oriented so that higher = more attractive.

Inputs are daily frames (index = trading day, columns = asset). Every signal is a trailing window ending
at the close of the row's day. Returns are measured against cash and divided by volatility where the
literature does so, which is what makes a bond and an equity index comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

YEAR = 252


def _vol(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None).rolling(YEAR).std() * np.sqrt(YEAR)


def _log_excess(prices: pd.DataFrame, cash_rate: pd.Series) -> pd.DataFrame:
    """Log price relative to a cash account."""
    return np.log(prices).sub(np.log1p(cash_rate.reindex(prices.index)).cumsum(), axis=0)


def carry(prices: pd.DataFrame, distributions: pd.DataFrame, cash_rate: pd.Series) -> pd.DataFrame:
    """Trailing-year distribution yield minus the current cash rate, per unit of volatility.

    ``distributions`` is each day's distribution as a fraction of the price (zero on other days; NaN
    where the asset's carry is unknown). After Koijen, Moskowitz, Pedersen and Vrugt (2018).
    """
    cash_yield = cash_rate.reindex(prices.index).rolling(21).sum() * 12
    return distributions.rolling(YEAR).sum().sub(cash_yield, axis=0) / _vol(prices)


def momentum(
    prices: pd.DataFrame, cash_rate: pd.Series, *, lookback: int = YEAR, skip: int = 21
) -> pd.DataFrame:
    """Return over cash from ``lookback`` to ``skip`` days ago, per unit of volatility."""
    level = _log_excess(prices, cash_rate)
    return (level.shift(skip) - level.shift(lookback)) / _vol(prices)


def long_term_reversal(
    prices: pd.DataFrame, cash_rate: pd.Series, *, lookback: int = 5 * YEAR, smooth: int = YEAR
) -> pd.DataFrame:
    """Value proxy: minus the return over cash since about ``lookback`` days ago, per unit of volatility.

    The old price is an average over ``smooth`` days centred on that date (all in the past), as in
    Asness, Moskowitz and Pedersen (2013) for assets without a book value.
    """
    level = _log_excess(prices, cash_rate)
    old = level.rolling(smooth).mean().shift(lookback - smooth // 2)
    return -(level - old) / _vol(prices)


def negative_skew(prices: pd.DataFrame, *, window: int = YEAR) -> pd.DataFrame:
    """Minus the skewness of daily returns: assets with crash risk pay more (Baltas and Salinas 2022)."""
    return -prices.pct_change(fill_method=None).rolling(window).skew()
