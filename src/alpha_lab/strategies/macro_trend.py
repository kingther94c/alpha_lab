"""Multi-asset trend: a risk-balanced long-only mix, and the same mix scaled by each asset's trend.

Both books size every asset to the same volatility and give each asset class the same share, so the
only difference between them is the trend signal — which is what a comparison should measure.
All frames are indexed by decision day and use data up to that day's close; ``run_backtest`` trades
a bar later. Pass the rows of the rebalance dates to the engine.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_lab.portfolio.vol_target import vol_sized_weights

# Asset class -> ETFs. Classes share the risk budget equally, and so do the assets inside a class.
MACRO_CLASSES: dict[str, list[str]] = {
    "equity": ["SPY", "EFA", "EEM"],
    "rates": ["IEF", "TLT"],
    "credit": ["LQD", "HYG"],
    "real": ["GLD", "DBC"],
}
LOOKBACKS = (63, 126, 252)   # trading days: about 3, 6 and 12 months


def trend_score(
    prices: pd.DataFrame, cash_rate: pd.Series, *, lookbacks: Sequence[int] = LOOKBACKS
) -> pd.DataFrame:
    """Average sign of the return in excess of cash over several lookbacks, in [-1, 1].

    ``cash_rate`` is the per-bar rate on ``prices.index`` (``data.loaders.fred.load_cash_rate``).
    NaN until the longest lookback is available.
    """
    log_price = np.log(prices)
    log_cash = np.log1p(cash_rate.reindex(prices.index)).cumsum()
    signs = [np.sign(log_price.diff(n).sub(log_cash.diff(n), axis=0)) for n in lookbacks]
    return sum(signs) / len(signs)


def risk_balanced_weights(
    prices: pd.DataFrame,
    classes: dict[str, list[str]],
    *,
    asset_vol: float = 0.10,
    vol_window: int = 63,
    max_leverage: float = 2.0,
    min_history: int = 252,
) -> pd.DataFrame:
    """Long-only weights: each asset at ``asset_vol``, equal shares per class and within a class.

    An asset joins once it has ``min_history`` days of prices; shares are split over the assets and
    classes live on that day, so a class without data yet does not leave capital idle.
    """
    returns = prices.pct_change(fill_method=None)
    vol = returns.rolling(vol_window).std() * np.sqrt(252)
    size = vol_sized_weights(vol, target_vol=asset_vol, max_leverage=max_leverage)
    live = size.notna() & prices.shift(min_history).notna()

    share = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    n_classes = sum(live[assets].any(axis=1).astype(int) for assets in classes.values())
    for assets in classes.values():
        per_asset = 1.0 / (live[assets].sum(axis=1) * n_classes)
        share[assets] = live[assets].astype(float).mul(per_asset, axis=0)
    return (size * share).where(live, 0.0)


def macro_trend_weights(
    prices: pd.DataFrame,
    cash_rate: pd.Series,
    classes: dict[str, list[str]],
    *,
    lookbacks: Sequence[int] = LOOKBACKS,
    long_short: bool = False,
    **sizing,
) -> pd.DataFrame:
    """``risk_balanced_weights`` scaled by trend: long/flat (0 to 1), or long/short (-1 to 1)."""
    score = trend_score(prices, cash_rate, lookbacks=lookbacks)
    exposure = score if long_short else (score + 1) / 2
    return risk_balanced_weights(prices, classes, **sizing) * exposure.fillna(0.0)
