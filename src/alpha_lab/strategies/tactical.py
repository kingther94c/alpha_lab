"""Tactical timing as a strategy of its own: hold the strongest assets of a menu, or cash. Decided at month-end.

Inputs are month-end levels, so assets with only monthly history can take part.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_lab.portfolio.vol_target import vol_sized_weights

LOOKBACKS = (3, 6, 12)         # months


def _strength(prices: pd.DataFrame, lookbacks: Sequence[int]) -> pd.DataFrame:
    """Average return over the lookbacks; NaN until the longest is available."""
    return sum(prices / prices.shift(n) - 1 for n in lookbacks) / len(lookbacks)


def leaders(
    prices: pd.DataFrame, cash: pd.Series, menu: Sequence[str], *, slots: int = 2, lookbacks: Sequence[int] = LOOKBACKS,
    than: str | None = None,
) -> pd.DataFrame:
    """Share of the strategy given to each asset: ``1 / slots`` for the strongest that beat cash (and ``than``), else zero.

    A slot nobody qualifies for stays in cash. ``cash`` is a T-bill index.
    """
    strength = _strength(prices, lookbacks)
    hurdle = _strength(cash.to_frame("cash"), lookbacks)["cash"]
    if than is not None:
        hurdle = pd.concat([hurdle, strength[than]], axis=1).max(axis=1, skipna=False)
    lead = strength[list(menu)].sub(hurdle, axis=0)
    chosen = (lead.rank(axis=1, ascending=False, method="first") <= slots) & (lead > 0)
    return (chosen / slots).reindex(columns=prices.columns, fill_value=0.0)


def size_by_monthly_vol(
    shares: pd.DataFrame, prices: pd.DataFrame, *, target_vol: float = 0.10, window: int = 36, max_leverage: float = 2.0
) -> pd.DataFrame:
    """Weights that give every held asset ``target_vol``, from the volatility of monthly returns. May add up to more than one."""
    returns = prices.pct_change(fill_method=None)
    vol = returns.rolling(window, min_periods=12).std() * np.sqrt(12)
    return shares * vol_sized_weights(vol, target_vol=target_vol, max_leverage=max_leverage).fillna(0.0)
