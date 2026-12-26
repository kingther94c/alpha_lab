"""Daily multi-asset panel back to the late 1980s: ETFs, extended backwards with older stand-ins.

Before an ETF exists its return is that of an index or bond fund (or gold futures) of the same asset
class. The stand-ins show whether an effect was there; they are not what one could have traded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
