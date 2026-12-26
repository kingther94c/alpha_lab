"""One way to run and judge a book, for every study.

A book is a frame of target weights at decision dates. :func:`excess_returns` turns it into returns over cash after all costs,
long-only or long/short; :func:`by_era` does so with each era's costs; the rest compares the result with a benchmark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from alpha_lab.analytics.returns import pool_at_vol, sharpe
from alpha_lab.backtest.vector import run_backtest
from alpha_lab.stats.tests import newey_west_tstat, sharpe_difference

Eras = dict[str, tuple[slice, float]]          # name -> (dates, one-way cost in basis points)


def excess_returns(
    weights: pd.DataFrame, prices: pd.DataFrame, cash: pd.Series, *, bps: float, borrow_spread: float = 0.0, short_fee: float = 0.0
) -> pd.Series:
    """Daily return over cash, after trading costs. Every weight earns its asset and pays the cash rate, so shorts earn interest.

    ``borrow_spread`` (a year, over cash) is charged on longs above the capital, ``short_fee`` (a year) on the shorts.
    """
    res = run_backtest(weights, prices, costs_bps=0.0, slippage_bps=bps)
    longs, shorts = res.weights.clip(lower=0.0).sum(axis=1), -res.weights.clip(upper=0.0).sum(axis=1)
    extra = (longs - 1).clip(lower=0.0) * borrow_spread + shorts * short_fee
    return res.returns - res.weights.sum(axis=1) * cash - extra / 252


def by_era(weights: pd.DataFrame, prices: pd.DataFrame, cash: pd.Series, eras: Eras, **charges) -> dict[str, pd.Series]:
    """:func:`excess_returns` in each era at that era's cost."""
    return {name: excess_returns(weights, prices, cash, bps=bps, **charges).loc[span] for name, (span, bps) in eras.items()}


def pooled(book: dict[str, pd.Series]) -> pd.Series:
    """The eras joined, each at 10% volatility, so that no era dominates because it was wild."""
    return pool_at_vol(list(book.values()))


def at_vol(returns: pd.Series, vol: float = 0.10) -> pd.Series:
    """A stream of returns over cash levered to ``vol`` at the cash rate (full-sample scaling: for display, not for trading)."""
    return returns * vol / (returns.std() * np.sqrt(252))


def alpha(returns: pd.Series, benchmark: pd.Series, *, lags: int = 6) -> dict[str, float]:
    """Beta to the benchmark and the yearly return it does not explain, from monthly sums, with a Newey-West t."""
    m = pd.concat([returns, benchmark], axis=1, keys=["x", "y"]).resample("ME").sum()
    fit = sm.OLS(m["x"], sm.add_constant(m["y"])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"beta": fit.params["y"], "alpha/yr": fit.params["const"] * 12, "alpha t": fit.tvalues["const"], "corr": m["x"].corr(m["y"])}


def report(book: dict[str, pd.Series], benchmark: dict[str, pd.Series] | None = None) -> dict[str, float]:
    """Sharpe ratio per era and pooled with its t; with a benchmark also the Sharpe difference at equal volatility and its t."""
    joined = pooled(book)
    out = {**{e: float(sharpe(x)) for e, x in book.items()}, "pooled": float(sharpe(joined)), "t": newey_west_tstat(joined)}
    if benchmark is not None:
        diff = sharpe_difference(joined, pooled(benchmark))
        out |= {"difference": diff["diff"], "difference t": diff["t"]}
    return out
