"""Daily multi-asset panel back to the late 1980s: ETFs, extended backwards with older stand-ins.

Before an ETF exists its return is that of an index or bond fund (or gold futures) of the same asset
class. The stand-ins show whether an effect was there; they are not what one could have traded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.data.loaders.fred import load_series
from alpha_lab.data.loaders.french import load_french_daily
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
