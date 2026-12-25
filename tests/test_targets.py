import numpy as np
import pandas as pd
import pytest

from alpha_lab.data.holdout import PMHoldout
from alpha_lab.ml.targets import (
    forward_max_drawdown,
    forward_realized_variance,
    forward_return,
    forward_return_rank,
)


def test_forward_realized_variance_sums_the_next_h_squared_returns():
    r = pd.Series([0.01, 0.02, -0.03, 0.01, 0.00, 0.02])
    fwd = forward_realized_variance(r, horizon=2)
    # fwd[t] = r[t+1]^2 + r[t+2]^2 — nothing from bar t itself.
    assert fwd.iloc[0] == pytest.approx(0.02**2 + 0.03**2)
    assert fwd.iloc[3] == pytest.approx(0.00**2 + 0.02**2)
    assert fwd.iloc[-2:].isna().all()          # no full window left


def test_forward_realized_variance_is_nan_if_the_window_has_a_gap():
    r = pd.DataFrame({"a": [0.01, np.nan, 0.02, 0.01, 0.03], "b": 0.01})
    fwd = forward_realized_variance(r, horizon=2)
    assert fwd["a"].isna().tolist() == [True, False, False, True, True]
    assert fwd["b"].iloc[0] == pytest.approx(2e-4)


def test_forward_realized_variance_masks_labels_that_reach_into_the_holdout():
    idx = pd.date_range("2022-12-20", periods=20, freq="D")
    r = pd.Series(0.01, index=idx)
    ho = PMHoldout(pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC"))

    fwd = forward_realized_variance(r, horizon=3, holdout=ho)

    # 2022-12-28 is the last decision time whose 3-bar window ends before the holdout.
    assert fwd.loc[:"2022-12-28"].notna().all()
    assert fwd.loc["2022-12-29":].isna().all()

    # A wide frame is masked row by row, and the input is left untouched.
    wide = pd.DataFrame({"a": r, "b": 2 * r})
    fwd_wide = forward_realized_variance(wide, horizon=3, holdout=ho)
    assert fwd_wide.loc[:"2022-12-28"].notna().all().all()
    assert fwd_wide.loc["2022-12-29":].isna().all().all()
    assert wide.notna().all().all()


def test_forward_return_compounds_the_next_h_bars_and_is_nan_without_a_full_window():
    r = pd.DataFrame({"a": [0.50, 0.10, 0.20, -0.10, 0.05], "b": [np.nan, np.nan, 0.01, 0.02, 0.03]})
    fwd = forward_return(r, horizon=2)
    # fwd[t] compounds r[t+1], r[t+2] — the 50% return of bar t itself is not in it.
    assert fwd["a"].iloc[0] == pytest.approx(1.10 * 1.20 - 1)
    assert fwd["a"].iloc[-2:].isna().all()
    # "b" starts at bar 2: its first complete forward window belongs to bar 1.
    assert fwd["b"].isna().tolist() == [True, False, False, True, True]
    assert fwd["b"].iloc[1] == pytest.approx(1.01 * 1.02 - 1)


def test_forward_return_rank_is_centred_and_ranks_only_assets_with_a_label():
    r = pd.DataFrame({"a": [0.0, 0.03, 0.0], "b": [0.0, 0.01, 0.0], "c": [0.0, 0.02, 0.0],
                      "d": [np.nan, np.nan, 0.0]})
    rank = forward_return_rank(r, horizon=1)
    # Bar 0 looks at bar 1: a best, c middle, b worst; d has no return there.
    assert rank.iloc[0][["b", "c", "a"]].tolist() == pytest.approx([-1 / 3, 0.0, 1 / 3])
    assert np.isnan(rank.iloc[0]["d"])
    assert rank.iloc[0].sum() == pytest.approx(0.0)
    assert rank.iloc[-1].isna().all()


def test_forward_return_rank_is_masked_at_the_holdout():
    idx = pd.date_range("2022-12-20", periods=20, freq="D")
    rs = np.random.RandomState(0)
    r = pd.DataFrame(rs.randn(20, 6) * 0.01, index=idx)
    ho = PMHoldout(pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC"))
    rank = forward_return_rank(r, horizon=3, holdout=ho)
    assert rank.loc[:"2022-12-28"].notna().all().all()
    assert rank.loc["2022-12-29":].isna().all().all()


def test_forward_max_drawdown_is_the_worst_close_in_the_next_h_bars():
    r = pd.Series([-0.50, -0.10, 0.05, -0.02, 0.10, 0.01, 0.02])
    dd = forward_max_drawdown(r, horizon=3)
    # From bar 0: closes at 0.90, 0.945, 0.9261 of today's — the 50% loss of bar 0 itself is not counted.
    assert dd.iloc[0] == pytest.approx(-0.10)
    # From bar 3: every later close is higher, so the "drawdown" is the smallest gain.
    assert dd.iloc[3] == pytest.approx(0.10)
    assert dd.iloc[-3:].isna().all()

    gap = pd.Series([0.0, -0.10, np.nan, 0.05, 0.01, 0.02])
    assert forward_max_drawdown(gap, horizon=2).isna().tolist() == [True, True, False, False, True, True]


def test_forward_max_drawdown_is_masked_at_the_holdout():
    idx = pd.date_range("2022-12-20", periods=20, freq="D")
    r = pd.Series(-0.01, index=idx)
    ho = PMHoldout(pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC"))
    dd = forward_max_drawdown(r, horizon=3, holdout=ho)
    assert dd.loc[:"2022-12-28"].notna().all() and dd.loc["2022-12-29":].isna().all()
    assert dd.iloc[0] == pytest.approx(0.99**3 - 1)
