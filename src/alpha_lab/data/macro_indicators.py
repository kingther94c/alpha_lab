"""A library of macro indicators, month-end and as they were known at the time.

Only series that are not revised, or hardly so: market yields, consumer prices and unemployment without seasonal
adjustment, surveys, currencies, oil. Industrial production, payrolls, housing permits and the financial-conditions indices are left out:
FRED serves today's version of them, which nobody had then.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.data.loaders.fred import load_series
from alpha_lab.data.loaders.long_history import load_shiller_earnings_yield
from alpha_lab.strategies.macro_state import as_released

# name: what it measures, and why it might predict returns
INDICATORS = {
    "term_spread": "10-year minus 3-month yield: the reward for holding bonds; low before recessions",
    "short_rate_change": "3-month yield, change over a year: monetary policy",
    "long_yield_change": "10-year yield, change over a year: tightening conditions",
    "real_short_rate": "3-month yield minus inflation: the real cost of holding anything but cash",
    "credit_spread": "Baa minus 10-year yield: the reward for bearing default risk",
    "credit_spread_change": "the same, change over a year: stress building or easing",
    "inflation": "consumer price inflation over a year",
    "inflation_change": "inflation, change over a year",
    "unemployment_change": "unemployment rate, change over a year: the cycle",
    "sentiment_change": "University of Michigan sentiment, change over a year",
    "dollar_change": "trade-weighted dollar against advanced economies, over a year",
    "oil_change": "oil price over a year: costs and inflation to come",
    "earnings_yield": "ten-year average earnings over the S&P 500 price (1 / CAPE): valuation",
    "stock_volatility": "volatility of daily stock returns over three months: fear and risk premia",
}


def load_macro_indicators(stock_returns: pd.Series, *, end: str, snapshot: str) -> pd.DataFrame:
    """One row per month (stamped with its last trading day), one column per entry of ``INDICATORS``.

    ``stock_returns`` are daily and set the calendar. Yields use the day before the last trading day; monthly statistics wait
    until they are out (``as_released``); the survey, oil, dollar and Baa averages of a month are used from its end or later.
    """
    days = stock_returns.index
    month_ends = pd.DatetimeIndex(pd.Series(days, index=days).groupby(days.to_period("M")).last())
    last = pd.Timestamp(end) - pd.Timedelta(days=1)
    ids = ["DGS10", "DTB3", "BAA", "CPIAUCNS", "UNRATENSA", "UMCSENT", "TWEXMMTH", "DTWEXAFEGS", "WTISPLC"]
    fred = {i: load_series([i], end=str(last.date()), snapshot=snapshot)[i].dropna() for i in ids}

    def daily(series: pd.Series) -> pd.Series:
        return series.reindex(series.index.union(days)).ffill().reindex(days).shift(1).loc[month_ends]

    def average(series: pd.Series, lag: int = 0) -> pd.Series:
        """Monthly averages by calendar month, ``lag`` months late."""
        by_month = series.groupby(series.index.to_period("M")).mean()
        return pd.Series(by_month.reindex(month_ends.to_period("M") - lag).to_numpy(), index=month_ends)

    def released(series: pd.Series) -> pd.Series:
        return as_released(series, month_ends)

    ten, bill = daily(fred["DGS10"]), daily(fred["DTB3"])
    inflation = np.log(fred["CPIAUCNS"]).diff(12) * 100
    spread = average(fred["BAA"]) - average(fred["DGS10"])
    # The old index ends in 2019 and the new one starts in 2006: join their monthly changes in 2007.
    old, new = (np.log(fred[i].groupby(fred[i].index.to_period("M")).mean()).diff() for i in ("TWEXMMTH", "DTWEXAFEGS"))
    dollar = pd.concat([old[old.index < "2007-01"], new[new.index >= "2007-01"]]).cumsum()
    dollar = pd.Series(dollar.reindex(month_ends.to_period("M") - 1).to_numpy(), index=month_ends)
    value = load_shiller_earnings_yield(end=end, snapshot=snapshot)
    out = pd.DataFrame({
        "term_spread": ten - bill,
        "short_rate_change": bill.diff(12),
        "long_yield_change": ten.diff(12),
        "real_short_rate": bill - released(inflation),
        "credit_spread": spread,
        "credit_spread_change": spread.diff(12),
        "inflation": released(inflation),
        "inflation_change": released(inflation.diff(12)),
        "unemployment_change": released(fred["UNRATENSA"].diff(12)),
        "sentiment_change": average(fred["UMCSENT"], lag=1).ffill(limit=2).diff(12),       # quarterly before 1978
        "dollar_change": dollar.diff(12),
        "oil_change": np.log(average(fred["WTISPLC"], lag=1)).diff(12),
        "earnings_yield": average(value, lag=1),
        "stock_volatility": (stock_returns.rolling(63).std() * np.sqrt(252)).loc[month_ends],
    }, index=month_ends)
    return out[list(INDICATORS)]
