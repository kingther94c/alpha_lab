"""Summary statistics for a strategy return stream."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.analytics.returns import annualized_vol, drawdown, sharpe


def summary(returns: pd.Series, periods: int = 252) -> dict[str, float]:
    """Return the common performance stats for a return stream.

    Keys: CAGR, AnnVol, Sharpe, Sortino, MaxDD, Calmar, HitRate, NPeriods.
    """
    r = returns.dropna()
    if r.empty:
        return {}

    n = len(r)
    total = float((1 + r).prod())
    cagr = total ** (periods / n) - 1
    vol = float(annualized_vol(r, periods=periods))
    shp = float(sharpe(r, periods=periods))

    downside = r[r < 0]
    sortino = float((r.mean() / downside.std()) * np.sqrt(periods)) if len(downside) > 1 else float("nan")

    dd = drawdown(r)
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else float("nan")

    return {
        "CAGR": cagr,
        "AnnVol": vol,
        "Sharpe": shp,
        "Sortino": sortino,
        "MaxDD": max_dd,
        "Calmar": calmar,
        "HitRate": float((r > 0).mean()),
        "NPeriods": n,
    }


def monthly_table(returns: pd.Series) -> pd.DataFrame:
    """Year × month matrix of compounded monthly returns, plus a YTD column."""
    r = returns.dropna()
    if r.empty:
        return pd.DataFrame()

    monthly = (1 + r).resample("ME").prod() - 1
    df = monthly.to_frame("r")
    df["year"] = df.index.year
    df["month"] = df.index.month
    table = df.pivot(index="year", columns="month", values="r")
    table.columns = [pd.Timestamp(2000, m, 1).strftime("%b") for m in table.columns]

    yearly = (1 + r).resample("YE").prod() - 1
    yearly.index = yearly.index.year
    table["YTD"] = yearly.reindex(table.index)
    return table


def scorecard(excess: pd.Series, cash: pd.Series, periods: int = 252) -> dict[str, float]:
    """One portfolio on many measures: return, risk, and how long and how deep the bad times were.

    ``excess`` is the return over cash; everything but the Sharpe ratio uses the total return. ``Underwater`` is the
    longest time below an earlier peak, in years; ``Ulcer`` the root mean square drawdown; ``Worst5y`` the lowest annualized
    return over five years.
    """
    total = excess + cash.reindex(excess.index)
    dd = drawdown(total)
    wealth = (1 + total).cumprod()
    at_peak = pd.Series(np.where(dd >= 0, np.arange(len(dd)), np.nan), index=dd.index).ffill().fillna(-1)
    stats = summary(total, periods)
    return {
        "CAGR": stats["CAGR"], "AnnVol": stats["AnnVol"], "Sharpe": float(sharpe(excess, periods=periods)),
        "MaxDD": stats["MaxDD"], "Calmar": stats["Calmar"], "Ulcer": float(np.sqrt((dd**2).mean())),
        "Underwater": float((np.arange(len(dd)) - at_peak).max() / periods),
        "WorstYear": float(((1 + total).groupby(total.index.year).prod() - 1).min()),
        "Worst5y": float(((wealth / wealth.shift(5 * periods)) ** (1 / 5) - 1).min()),
    }
