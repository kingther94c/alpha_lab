import numpy as np
import pandas as pd
import pytest

from alpha_lab.analytics.factor import ic_series, quantile_returns, rank_ic


def _panel(seed: int = 0, dates: int = 30, assets: int = 12):
    rs = np.random.RandomState(seed)
    idx = pd.date_range("2020-01-31", periods=dates, freq="ME")
    cols = [f"a{i}" for i in range(assets)]
    fwd = pd.DataFrame(rs.randn(dates, assets) * 0.05, index=idx, columns=cols)
    scores = 0.5 * fwd + pd.DataFrame(rs.randn(dates, assets) * 0.05, index=idx, columns=cols)
    return scores, fwd


def test_ic_series_matches_a_row_by_row_spearman_with_missing_cells():
    scores, fwd = _panel()
    scores.iloc[3, 2] = np.nan
    fwd.iloc[5, 7] = np.nan

    out = ic_series(scores, fwd)

    expected = pd.Series({t: rank_ic(scores.loc[t], fwd.loc[t]) for t in scores.index})
    pd.testing.assert_series_equal(out, expected, check_names=False, check_freq=False)
    assert out.mean() > 0.3


def test_ic_series_extremes_and_too_few_assets():
    scores, fwd = _panel()
    assert ic_series(fwd, fwd).tolist() == pytest.approx([1.0] * len(fwd))
    assert ic_series(-fwd, fwd).tolist() == pytest.approx([-1.0] * len(fwd))
    assert ic_series(fwd ** 3, fwd, method="pearson").max() < 1.0      # monotone but not linear

    thin = scores.copy()
    thin.iloc[0, 4:] = np.nan                                           # 4 assets left on date 0
    out = ic_series(thin, fwd, min_assets=5)
    assert np.isnan(out.iloc[0]) and out.iloc[1:].notna().all()

    flat = pd.DataFrame(1.0, index=scores.index, columns=scores.columns)
    assert ic_series(flat, fwd).isna().all()                           # a constant score ranks nothing


def test_quantile_returns_rise_with_a_score_that_ranks_assets():
    scores, fwd = _panel(seed=2, dates=200)
    out = quantile_returns(scores, fwd, n=3)

    assert list(out.columns) == [1, 2, 3]
    assert out[1].mean() < out[2].mean() < out[3].mean()
    # Bucket means are means of the forward returns of the assets in the bucket.
    t = scores.index[0]
    top = scores.loc[t].rank(pct=True) > 2 / 3
    assert out.loc[t, 3] == pytest.approx(fwd.loc[t][top].mean())
