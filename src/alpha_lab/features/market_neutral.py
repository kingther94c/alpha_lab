"""Taking the market out of returns: what an asset does beyond its beta.

Assets differ in beta and in volatility. Ranking raw returns therefore mostly ranks betas after a strong or weak market, and a
"stock-picking" book built on it is a market bet. Every beta here is known before the return it is applied to.
"""

from __future__ import annotations

import pandas as pd


def rolling_beta(
    returns: pd.DataFrame, market: pd.Series, *, window: int = 252, overlap: int = 3, shrink: float = 0.2
) -> pd.DataFrame:
    """Beta to the market from ``overlap``-day returns over ``window`` days, pulled a fifth of the way to one.

    Overlapping returns catch stocks that react a day late; shrinking corrects extreme estimates, which tend to be errors. These settings
    were chosen on 49 US industries (1960-2022) for the smallest market exposure left after hedging: 0.02 between the high-beta and the
    low-beta fifth, against -0.20 with plain daily betas. No strategy return was looked at.
    """
    x, m = returns.rolling(overlap).sum(), market.rolling(overlap).sum()
    enough = int(0.8 * window)
    beta = x.rolling(window, min_periods=enough).cov(m).div(m.rolling(window, min_periods=enough).var(), axis=0)
    return (1 - shrink) * beta + shrink


def residual_returns(returns: pd.DataFrame, market: pd.Series, beta: pd.DataFrame) -> pd.DataFrame:
    """Return minus yesterday's beta times the market's return: the profit of the asset hedged with the market.

    ``returns`` and ``market`` are over cash; ``beta`` at ``t`` uses data up to ``t`` and is applied to the next row.
    """
    return returns - beta.shift(1).mul(market, axis=0)
