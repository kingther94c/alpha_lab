"""Daily returns of the 49 US industries of the Kenneth French library, with the market and cash on the same days."""

from __future__ import annotations

import pandas as pd

from alpha_lab.data.loaders.french import load_french_daily


def load_industry_panel(end: str, *, snapshot: str, start: str = "1926-07-01") -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """(industry returns over cash, market return over cash, cash rate per day), before ``end`` (exclusive).

    Value-weighted, every listed US stock including those that later failed, gross of costs. An industry is NaN before it has stocks.
    """
    industries = load_french_daily("49_Industry_Portfolios_daily", end=end, snapshot=snapshot).loc[start:]
    factors = load_french_daily("F-F_Research_Data_Factors_daily", end=end, snapshot=snapshot).reindex(industries.index)
    return industries.sub(factors["RF"], axis=0), factors["Mkt-RF"].rename("market"), factors["RF"].rename("cash")
