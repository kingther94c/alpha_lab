"""Return math. Works on Series or DataFrame of prices/returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

Frame = pd.Series | pd.DataFrame


def simple_returns(prices: Frame) -> Frame:
    """Arithmetic returns: p_t / p_{t-1} - 1."""
    return prices.pct_change()


def log_returns(prices: Frame) -> Frame:
    """Continuously-compounded returns: ln(p_t / p_{t-1})."""
    return np.log(prices / prices.shift(1))


def cumulative_returns(returns: Frame) -> Frame:
    """Compound simple returns into a wealth index starting at 1."""
    return (1 + returns.fillna(0)).cumprod()


def drawdown(returns: Frame) -> Frame:
    """Drawdown series from simple returns (peak-to-trough, as a negative fraction)."""
    wealth = cumulative_returns(returns)
    peak = wealth.cummax()
    return wealth / peak - 1


def max_drawdown_episode(wealth: pd.Series) -> dict:
    """Locate the worst drawdown in a wealth index and measure how long it ran.

    "Length" is the *underwater* length: peak to the first observation that
    regains the peak. If the peak is never regained the episode is censored at
    the end of the sample and ``recovered`` is False — reporting peak-to-trough
    only would flatter a strategy that simply never came back.

    Returns keys: max_dd, peak, trough, recovery, n_to_trough, n_underwater,
    recovered.
    """
    w = wealth.dropna()
    if w.empty:
        return {"max_dd": float("nan"), "peak": None, "trough": None, "recovery": None,
                "n_to_trough": 0, "n_underwater": 0, "recovered": False}

    dd = w / w.cummax() - 1
    trough = dd.idxmin()
    pre = w.loc[:trough]
    peak = pre.idxmax()
    peak_level = float(pre.loc[peak])

    post = w.loc[trough:]
    regained = post[post >= peak_level]
    recovered = not regained.empty
    recovery = regained.index[0] if recovered else w.index[-1]

    idx = w.index
    return {
        "max_dd": float(dd.min()),
        "peak": peak,
        "trough": trough,
        "recovery": recovery,
        "n_to_trough": int(idx.get_loc(trough) - idx.get_loc(peak)),
        "n_underwater": int(idx.get_loc(recovery) - idx.get_loc(peak)),
        "recovered": recovered,
    }


def annualized_vol(returns: Frame, periods: int = 252) -> Frame | float:
    """sqrt(periods) * std. Default assumes daily returns."""
    return returns.std() * np.sqrt(periods)


def sharpe(returns: Frame, rf: float = 0.0, periods: int = 252) -> Frame | float:
    """Naive Sharpe: (mean(excess) / std(excess)) * sqrt(periods).

    ``rf`` is a per-period risk-free rate (same freq as ``returns``).
    """
    excess = returns - rf
    mu = excess.mean()
    sd = excess.std()
    return (mu / sd) * np.sqrt(periods)
