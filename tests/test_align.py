import numpy as np
import pandas as pd
import pytest

from alpha_lab.data.align import align_prices, forward_returns, resample_ohlcv


def test_forward_returns_horizon_1_is_next_period():
    r = pd.Series([0.01, 0.02, -0.01, 0.03])
    fwd = forward_returns(r, horizon=1)
    # fwd[t] == r[t+1]
    assert fwd.iloc[0] == pytest.approx(0.02)
    assert fwd.iloc[1] == pytest.approx(-0.01)
    assert fwd.iloc[2] == pytest.approx(0.03)
    assert np.isnan(fwd.iloc[-1])


def test_forward_returns_horizon_h_compounds():
    r = pd.Series([0.0, 0.10, -0.10, 0.05, 0.01])
    fwd2 = forward_returns(r, horizon=2)
    # fwd[0] over next 2 periods = (1+0.10)*(1-0.10) - 1
    assert fwd2.iloc[0] == pytest.approx((1 + 0.10) * (1 - 0.10) - 1)
    # fwd[1] = (1-0.10)*(1+0.05) - 1
    assert fwd2.iloc[1] == pytest.approx((1 - 0.10) * (1 + 0.05) - 1)
    # Last two rows NaN.
    assert np.isnan(fwd2.iloc[-1])
    assert np.isnan(fwd2.iloc[-2])


def test_forward_returns_rejects_bad_horizon():
    r = pd.Series([0.01, 0.02])
    with pytest.raises(ValueError):
        forward_returns(r, horizon=0)


def test_align_prices_ffills_onto_calendar():
    dates = pd.to_datetime(["2024-01-02", "2024-01-04"])
    prices = pd.DataFrame({"A": [100.0, 101.0]}, index=dates)
    calendar = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])

    aligned = align_prices(prices, calendar)

    assert aligned.loc["2024-01-03", "A"] == pytest.approx(100.0)  # ffilled
    assert aligned.loc["2024-01-05", "A"] == pytest.approx(101.0)
    assert len(aligned) == len(calendar)


def test_align_prices_none_method_leaves_gaps():
    dates = pd.to_datetime(["2024-01-02", "2024-01-04"])
    prices = pd.DataFrame({"A": [100.0, 101.0]}, index=dates)
    calendar = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    aligned = align_prices(prices, calendar, method="none")
    assert np.isnan(aligned.loc["2024-01-03", "A"])


def test_resample_ohlcv_is_right_closed_on_open_time_stamps():
    # 1-minute bars stamped by open time, 00:00 .. 02:00 inclusive.
    idx = pd.date_range("2024-01-01 00:00", periods=121, freq="1min", tz="UTC")
    n = np.arange(121, dtype=float)
    df = pd.DataFrame(
        {"open": n, "high": n + 0.5, "low": n - 0.5, "close": n + 0.25, "volume": 1.0}, index=idx
    )
    out = resample_ohlcv(df, "1h")
    assert list(out.index) == list(pd.date_range("2024-01-01 00:00", periods=3, freq="1h", tz="UTC"))
    bar = out.loc["2024-01-01 01:00"]
    # (00:00, 01:00] in open-time stamps = source bars 1..60: ends with the bar that opens at 01:00.
    assert (bar["open"], bar["close"], bar["volume"]) == (1.0, 60.25, 60.0)
    assert (bar["high"], bar["low"]) == (60.5, 0.5)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]  # absent columns skipped
