"""Residual industry momentum: long what beat its beta over the past year, short what lagged it. Studies 25 and 26."""

from __future__ import annotations

import pandas as pd

from alpha_lab.features.market_neutral import monthly_residuals
from alpha_lab.features.transforms import centered_rank
from alpha_lab.portfolio.neutral import neutral_weights


def residual_momentum(resid: pd.DataFrame, vol: pd.DataFrame, *, lookback: int = 12) -> pd.DataFrame:
    """Sum of monthly residual returns over months 2 to ``lookback``, per unit of residual volatility. The latest month is skipped."""
    n = lookback - 1
    return resid.shift(1).rolling(n, min_periods=n).sum() / vol


def industry_momentum_weights(
    returns: pd.DataFrame, market: pd.Series, *, window: int = 252, lookback: int = 12
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(month-end weights with zero net and zero beta, 100% long and 100% short; the betas). Returns are daily and over cash."""
    beta, vol, resid = monthly_residuals(returns, market, window=window)
    return neutral_weights(centered_rank(residual_momentum(resid, vol, lookback=lookback)), beta, vol), beta
