"""Daily multi-asset panel back to the late 1980s: ETFs, extended backwards with older stand-ins.

Before an ETF exists its return is that of an index or bond fund (or gold futures) of the same asset
class. The stand-ins show whether an effect was there; they are not what one could have traded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.data.loaders.fred import load_cash_rate, load_series
from alpha_lab.data.loaders.french import load_french_daily, load_french_international
from alpha_lab.data.loaders.long_history import (
    load_aqr_commodities,
    load_frankfurt_gold,
    load_world_bank_gold,
)
from alpha_lab.data.loaders.yfinance import load_prices

STAND_INS: dict[str, list[str]] = {
    "SPY": ["VFINX"], "EFA": ["VEURX", "VPACX"], "EEM": ["VEIEX"], "IEF": ["VFITX"], "TLT": ["VUSTX"],
    "LQD": ["VWESX"], "HYG": ["VWEHX"], "GLD": ["GC=F"], "DBC": ["PCRIX"],
}
# Fund returns that do not fit that day's yield move: distributions Yahoo adjusted wrongly. Set to zero.
BAD_DAYS = [("1992-12-11", "VUSTX"), ("1992-12-31", "VUSTX"), ("1993-12-31", "VFITX")]


def load_macro_panel(end: str, *, snapshot: str, start: str = "1985-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Total-return prices and daily distributions (fraction of price), one column per ETF in ``STAND_INS``.

    ``end`` is exclusive. Indexed by US stock-market days. DBC's distributions are NaN: a commodity
    fund's payout says nothing about its carry.
    """
    tickers = [*STAND_INS, *(f for funds in STAND_INS.values() for f in funds)]
    full = load_prices(tickers, start, end, field="Adj Close", auto_adjust=False, snapshot=snapshot)
    price = load_prices(tickers, start, end, field="Close", auto_adjust=False, snapshot=snapshot)
    days = full.index[full["VFINX"].notna()]
    total, plain = (x.loc[days].ffill().pct_change(fill_method=None) for x in (full, price))
    distributions = (total - plain).clip(lower=0.0)
    for day, fund in BAD_DAYS:
        if pd.Timestamp(day) in days:
            total.loc[day, fund] = distributions.loc[day, fund] = 0.0

    def splice(x: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {etf: x[etf].fillna(x[funds].mean(axis=1, skipna=False)) for etf, funds in STAND_INS.items()})

    r, d = splice(total), splice(distributions)
    d["DBC"] = np.nan
    return (1 + r.fillna(0.0)).cumprod().where(r.notna()), d


def par_bond_returns(yields: pd.Series, years: float) -> pd.Series:
    """Daily total return of a constant-maturity par bond, from its yield in percent.

    Yesterday's bond (coupon = yesterday's yield, semi-annual) is repriced at today's yield, plus a day of
    coupon per calendar day passed.
    """
    y = yields.dropna() / 100.0
    coupon, n = y.shift(1), 2 * years
    discount = (1 + y / 2) ** -n
    price = coupon / y * (1 - discount) + discount
    days = y.index.to_series().diff().dt.days
    return price - 1 + coupon * days / 365.0


# Large-company portfolios: cheap, past winners, profitable.
FACTOR_SLEEVE = {"VALUE": ("6_Portfolios_2x3_daily", "BIG HiBM"), "WINNERS": ("6_Portfolios_ME_Prior_12_2_Daily", "BIG HiPRIOR"),
                 "PROFIT": ("6_Portfolios_ME_OP_2x3_daily", "BIG HiOP")}


def load_core_panel(end: str, *, snapshot: str) -> pd.DataFrame:
    """Daily total returns from 1962: SPY, TLT, IEF, and three large-company stock portfolios.

    Before its fund or ETF exists, SPY is the French US market, and TLT and IEF are par bonds priced from the 20- and
    10-year Treasury yields. VALUE, WINNERS and PROFIT are French portfolios throughout, gross of
    costs; PROFIT starts in 1963-07.
    """
    prices, _ = load_macro_panel(end, snapshot=snapshot)
    recent = prices[["SPY", "TLT", "IEF"]].pct_change(fill_method=None)
    ff = load_french_daily("F-F_Research_Data_Factors_daily", end=end, snapshot=snapshot)
    yields = load_series(["DGS10", "DGS20"], end=end, snapshot=snapshot)
    old = pd.DataFrame({"SPY": ff["Mkt-RF"] + ff["RF"], "TLT": par_bond_returns(yields["DGS20"].loc[:"1986-12-31"], 20),
                        "IEF": par_bond_returns(yields["DGS10"], 10)})
    old.loc["1973-01-04", "TLT"] = 0.0     # DGS20 changed definition that day (+0.74 points); not a market move
    days = ff.index[ff.index >= "1962-01-03"].union(recent.index)
    out = recent.reindex(days).fillna(old.reindex(days))
    for asset, (name, column) in FACTOR_SLEEVE.items():
        out[asset] = load_french_daily(name, end=end, snapshot=snapshot)[column].reindex(days)
    first = out[["SPY", "TLT", "IEF"]].dropna().index[0]
    out = out.loc[first:]
    out[["TLT", "IEF"]] = out[["TLT", "IEF"]].fillna(0.0)       # bond-market holidays
    return out


# Before the ETF: a mutual fund, and before that a French series (industries daily, regions monthly).
REGIONS = {"VGK": ("VEURX", "Ind_Eur_With_UK"), "EWJ": (None, "Japan"), "EEM": ("VEIEX", None), "FXI": (None, None)}
INDUSTRIES = {"COPX": "Mines", "XLE": "Oil", "GDX": "Gold"}
STAND_IN_FEE = 0.004           # a year, charged to French and price-only series
COMMODITY_FEE = 0.0085


def load_allocation_panel(end: str, *, snapshot: str) -> pd.DataFrame:
    """Daily total returns from 1975 for long-term mixes and tactical swaps. NaN until an asset has data.

    US stocks and bonds, gold and commodities, Europe, Japan, emerging markets (1994), China (2004), and copper miners,
    energy and gold miners. Where only monthly data exists (regions before their fund, commodities before 2002-07, gold
    1999-01 to 2000-08) the whole month's return falls on its last trading day, so daily volatility is not usable there.
    COPX before 2010 is the US non-ferrous mining industry, correlated 0.91 with it afterwards.
    """
    out = load_core_panel(end, snapshot=snapshot)[["SPY", "TLT", "IEF"]]
    days = out.index
    months = days.to_period("M")
    last_day = pd.Series(days, index=days).groupby(months).last()

    def on_last_day(monthly: pd.Series) -> pd.Series:
        by_month = monthly.groupby(monthly.index.to_period("M")).last().reindex(last_day.index)
        return pd.Series(by_month.to_numpy(), index=pd.DatetimeIndex(last_day)).reindex(days)

    def before(series: pd.Series, fill: pd.Series) -> pd.Series:
        """``fill`` up to the month in which ``series`` starts (its first full month), then ``series``."""
        first = series.first_valid_index()
        start = (first + pd.offsets.MonthBegin(1)).normalize() if first is not None else days[-1] + pd.Timedelta(days=1)
        return series.where(days >= start, fill.where(days < start))

    macro = load_macro_panel(end, snapshot=snapshot)[0].pct_change(fill_method=None).reindex(days)
    frankfurt = load_frankfurt_gold(end=end, snapshot=snapshot)
    daily_gold = frankfurt.reindex(days.union(frankfurt.index)).ffill().reindex(days).pct_change(fill_method=None)
    average = load_world_bank_gold(end=end, snapshot=snapshot)
    monthly_gold = on_last_day(average.pct_change())
    old_gold = daily_gold.where(days < "1999-01-01", monthly_gold.fillna(0.0))
    out["GLD"] = before(macro["GLD"], old_gold - STAND_IN_FEE / 252)

    cash = (1 + load_cash_rate(days, snapshot=snapshot)[0]).groupby(months).prod() - 1
    excess = load_aqr_commodities(end=end, snapshot=snapshot)
    cash.index = cash.index.to_timestamp(how="end").normalize()
    excess.index = excess.index + pd.offsets.MonthEnd(0)
    out["DBC"] = before(macro["DBC"], on_last_day(excess + cash - COMMODITY_FEE / 12).fillna(0.0))

    funds = [*REGIONS, *(fund for fund, _ in REGIONS.values() if fund), *INDUSTRIES]
    prices = load_prices(funds, "1985-01-01", end, field="Adj Close", auto_adjust=False, snapshot=snapshot)
    returns = prices.reindex(days).pct_change(fill_method=None)
    for etf, (fund, region) in REGIONS.items():
        series = before(returns[etf], returns[fund]) if fund else returns[etf]
        if region:
            monthly = load_french_international(region, end=end, snapshot=snapshot) - STAND_IN_FEE / 12
            series = before(series, on_last_day(monthly).fillna(0.0))
        out[etf] = series
    industries = load_french_daily("49_Industry_Portfolios_daily", end=end, snapshot=snapshot).reindex(days)
    for etf, industry in INDUSTRIES.items():
        out[etf] = before(returns[etf], industries[industry] - STAND_IN_FEE / 252)
    return out.loc["1975-01-01":]
