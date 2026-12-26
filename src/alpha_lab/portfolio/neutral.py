"""Long/short weights that carry a view on assets against each other and none on the market."""

from __future__ import annotations

import numpy as np
import pandas as pd


def neutral_weights(score: pd.DataFrame, beta: pd.DataFrame, vol: pd.DataFrame, *, gross: float = 2.0) -> pd.DataFrame:
    """Weights that follow ``score``, sum to zero and have zero beta.

    Start from ``score / vol``, so a view counts the same in a calm and in a wild asset, then make the smallest change (measured in risk)
    that removes the net position and the beta. ``gross`` is the sum of longs and shorts: 2 is 100% long and 100% short. ``vol`` is the
    volatility of the residual return. Dates with fewer than five usable assets are zero.
    """
    s, b, v = (x.reindex(index=score.index, columns=score.columns).to_numpy(float) for x in (score, beta, vol))
    out = np.zeros_like(s)
    for t in range(len(s)):
        ok = np.isfinite(s[t]) & np.isfinite(b[t]) & np.isfinite(v[t]) & (v[t] > 0)
        if ok.sum() < 5:
            continue
        exposures = np.column_stack([np.ones(ok.sum()), b[t, ok]])
        spread = exposures / v[t, ok, None] ** 2
        raw = s[t, ok] / v[t, ok]
        w = raw - spread @ np.linalg.lstsq(exposures.T @ spread, exposures.T @ raw, rcond=None)[0]
        size = np.abs(w).sum()
        if size > 1e-12:
            out[t, ok] = w * gross / size
    return pd.DataFrame(out, index=score.index, columns=score.columns)
