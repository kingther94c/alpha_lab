"""Multi-asset composite: a risk-balanced mix tilted by several signals at once.

Each signal is ranked across assets, the ranks are averaged with equal weight, and the average is ranked
again. The best asset gets twice its risk-balanced weight, the worst gets none. Nothing is fitted.
"""

from __future__ import annotations

import pandas as pd

from alpha_lab.features.cross_asset import carry, long_term_reversal, momentum, negative_skew
from alpha_lab.features.transforms import centered_rank
from alpha_lab.strategies.macro_trend import risk_balanced_weights


def macro_signals(
    prices: pd.DataFrame,
    distributions: pd.DataFrame,
    cash_rate: pd.Series,
    *,
    momentum_days: int = 252,
    value_days: int = 1260,
    skew_days: int = 252,
) -> dict[str, pd.DataFrame]:
    """The four signals, each oriented so that higher = more attractive."""
    return {
        "carry": carry(prices, distributions, cash_rate),
        "momentum": momentum(prices, cash_rate, lookback=momentum_days),
        "value": long_term_reversal(prices, cash_rate, lookback=value_days),
        "skew": negative_skew(prices, window=skew_days),
    }


def composite_tilt(signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rank of the average rank, in [-1, 1]. A signal missing for an asset is left out of its average."""
    ranks = [centered_rank(s) for s in signals.values()]
    known = sum(r.notna().astype(int) for r in ranks)
    average = sum(r.fillna(0.0) for r in ranks) / known.where(known > 0)
    return centered_rank(average.round(12))      # rounding keeps exact ties tied


def composite_weights(
    prices: pd.DataFrame, classes: dict[str, list[str]], signals: dict[str, pd.DataFrame], **sizing
) -> pd.DataFrame:
    """``risk_balanced_weights`` times (1 + tilt): long-only, between 0 and 2 times the base weight."""
    return risk_balanced_weights(prices, classes, **sizing) * (1 + composite_tilt(signals).fillna(0.0))
