"""Macro state: which assets the direction of growth, inflation, policy and credit favours.

Four indicators, each reduced to the sign of its change, times a fixed table of which way each asset
should react. In the spirit of macro momentum (Brooks 2017): markets are slow to price a trend in the
economy. The table is economic reasoning written down before any result, not an estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# +1: the asset should do well when the indicator is positive.
REACTION = pd.DataFrame(
    {"growth": [-1, -1, -1, 1, -1, 1],       # unemployment rate lower than a year ago
     "inflation": [-1, -1, -1, -1, 1, 1],    # inflation rate rising
     "policy": [-1, -1, -1, -1, -1, -1],     # two-year yield rising
     "credit": [-1, -1, 1, 1, -1, 1]},       # Baa spread narrowing
    index=["IEF", "TLT", "LQD", "HYG", "GLD", "DBC"],
)


def as_released(monthly: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Put a monthly statistic (stamped the first of its month) on trading days from when it was known.

    Month ``m`` is used from the 25th of month ``m + 1``. US unemployment comes out in the first days of
    that month and CPI around the middle.
    """
    known = monthly.dropna()
    known = known.set_axis(known.index + pd.DateOffset(months=1, days=24))
    return known.reindex(known.index.union(index)).ffill().reindex(index)


def macro_indicators(
    fred: pd.DataFrame, index: pd.DatetimeIndex, *, market_days: int = 252, inflation_months: int = 12
) -> pd.DataFrame:
    """Signs of growth, inflation, policy and credit on each day of ``index``.

    ``fred`` needs UNRATENSA, CPIAUCNS (not seasonally adjusted, so not revised), DGS2 and BAA10Y. Daily
    yields are lagged a day because they are published after the close.
    """
    jobless = fred["UNRATENSA"].dropna()
    inflation = np.log(fred["CPIAUCNS"].dropna()).diff(12)
    yields = fred[["DGS2", "BAA10Y"]].ffill()
    yields = yields.reindex(yields.index.union(index)).ffill().reindex(index).shift(1)
    change = yields.diff(market_days)
    out = {"growth": -as_released(jobless.diff(12).round(6), index),
           "inflation": as_released(inflation.diff(inflation_months), index),
           "policy": change["DGS2"], "credit": -change["BAA10Y"]}
    return np.sign(pd.DataFrame(out))


def macro_state_score(indicators: pd.DataFrame) -> pd.DataFrame:
    """Average of sign x reaction per asset, in [-1, 1]. NaN until every indicator is known."""
    reaction = REACTION[list(indicators.columns)]
    return indicators.dot(reaction.T) / reaction.shape[1]
