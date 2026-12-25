"""Factor analytics: IC, rank IC, quantile buckets and returns.

``ic`` / ``rank_ic`` score one cross-section (or one pooled series). ``ic_series`` and
``quantile_returns`` take date x asset panels and return one row per date, so a score
can be judged by its mean IC, the t-stat of that mean, and its stability over time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ic(factor: pd.Series, forward_returns: pd.Series) -> float:
    """Pearson correlation between factor and forward returns. NaNs dropped pairwise."""
    aligned = pd.concat([factor, forward_returns], axis=1).dropna()
    if aligned.empty:
        return float("nan")
    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))


def rank_ic(factor: pd.Series, forward_returns: pd.Series) -> float:
    """Spearman (rank) correlation — more robust to outliers than ``ic``."""
    aligned = pd.concat([factor, forward_returns], axis=1).dropna()
    if aligned.empty:
        return float("nan")
    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method="spearman"))


def ic_series(
    scores: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    method: str = "spearman",
    min_assets: int = 5,
) -> pd.Series:
    """Cross-sectional IC per date: correlation across assets of score and forward return.

    ``scores`` at ``t`` must be known at ``t``; ``forward_returns`` at ``t`` is the
    return after ``t``. Uses the assets that have both; dates with fewer than
    ``min_assets`` of them are NaN. ``method`` is ``"spearman"`` (rank IC) or ``"pearson"``.
    """
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'")
    s, f = scores.align(forward_returns, join="inner")
    both = s.notna() & f.notna()
    s, f = s.where(both), f.where(both)
    if method == "spearman":
        s, f = s.rank(axis=1), f.rank(axis=1)
    s, f = s.sub(s.mean(axis=1), axis=0), f.sub(f.mean(axis=1), axis=0)
    denom = np.sqrt((s ** 2).sum(axis=1) * (f ** 2).sum(axis=1))
    out = (s * f).sum(axis=1) / denom.where(denom > 0)
    return out.where(both.sum(axis=1) >= min_assets)


def quantile_buckets(factor: pd.Series | pd.DataFrame, n: int = 5) -> pd.Series | pd.DataFrame:
    """Assign each value to one of *n* quantile buckets (1..n).

    For a cross-sectional DataFrame (rows=date, cols=asset), ranks within each row.
    """
    if isinstance(factor, pd.DataFrame):
        return factor.apply(lambda row: pd.qcut(row, n, labels=False, duplicates="drop") + 1, axis=1)
    return pd.qcut(factor, n, labels=False, duplicates="drop") + 1


def quantile_returns(
    scores: pd.DataFrame, forward_returns: pd.DataFrame, n: int = 5
) -> pd.DataFrame:
    """Mean forward return of each score bucket per date (columns 1 = lowest .. n = highest).

    A score that ranks assets should give returns that rise from bucket 1 to bucket n;
    ``out[n] - out[1]`` is the long-short spread before costs.
    """
    s, f = scores.align(forward_returns, join="inner")
    both = s.notna() & f.notna()
    bucket = np.ceil(s.where(both).rank(axis=1, pct=True) * n)
    return pd.DataFrame({q: f.where(bucket == q).mean(axis=1) for q in range(1, n + 1)})
