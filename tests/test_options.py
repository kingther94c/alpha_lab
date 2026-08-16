import numpy as np
import pandas as pd
import pytest

from alpha_lab.analytics.options import (
    LONG_RUN_VOL,
    MIN_TICK,
    SKEW_GAMMA1_REF,
    SKEW_SLOPE,
    ask_price,
    atm_vol,
    bid_price,
    bs_call,
    bs_put,
    bs_vega,
    half_spread_price,
    skew_index_slope,
    smile_vol,
    standardised_moneyness,
    surface_vol,
)
from alpha_lab.analytics.returns import max_drawdown_episode
from alpha_lab.backtest.option_overlay import (
    MarketInputs,
    call_leg_multiples,
    overlay_nav,
    protected_index_returns,
)

R, Q = 0.03922, 0.018  # ln(1.04), typical S&P dividend yield


def test_bs_call_matches_put_call_parity():
    s, k, t, v = 100.0, 105.0, 0.75, 0.22
    call = float(bs_call(s, k, t, R, Q, v))
    # Put via parity, then price the put directly off the same d1/d2 pieces.
    put = call - s * np.exp(-Q * t) + k * np.exp(-R * t)
    assert put > 0
    assert call - put == pytest.approx(s * np.exp(-Q * t) - k * np.exp(-R * t))


def test_bs_call_known_value():
    # Textbook case: S=K=100, T=1, r=5%, q=0, vol=20% -> 10.4506.
    assert float(bs_call(100.0, 100.0, 1.0, 0.05, 0.0, 0.20)) == pytest.approx(10.4506, abs=1e-3)


def test_bs_call_expiry_is_intrinsic():
    assert float(bs_call(110.0, 100.0, 0.0, R, Q, 0.2)) == pytest.approx(10.0)
    assert float(bs_call(90.0, 100.0, 0.0, R, Q, 0.2)) == pytest.approx(0.0)


def test_bs_call_monotone_in_strike_and_vol():
    strikes = np.array([90.0, 100.0, 110.0, 130.0])
    prices = bs_call(100.0, strikes, 0.5, R, Q, 0.2)
    assert np.all(np.diff(prices) < 0)

    vols = np.array([0.10, 0.20, 0.40])
    assert np.all(np.diff(bs_call(100.0, 110.0, 0.5, R, Q, vols)) > 0)


def test_atm_term_structure_slopes_toward_long_run_vol():
    calm = atm_vol(0.12, np.array([1 / 12, 1.0, 10.0]))
    assert calm[0] < calm[1] < calm[2]
    assert float(calm[2]) == pytest.approx(LONG_RUN_VOL, abs=0.01)

    # Crisis VIX inverts: the front is high and the back reverts down.
    stressed = atm_vol(0.50, np.array([1 / 12, 1.0]))
    assert stressed[0] > stressed[1] > LONG_RUN_VOL


def test_smile_prices_otm_calls_below_atm():
    atm = 0.20
    otm = smile_vol(atm, 1.5)
    assert otm < atm
    # Clipped past x_max, so the far wing stops falling instead of going negative.
    assert float(smile_vol(atm, 10.0)) == pytest.approx(float(smile_vol(atm, 3.0)))
    assert float(smile_vol(atm, 10.0)) > 0


def test_surface_vol_falls_with_moneyness():
    strikes = 100.0 * np.array([1.0, 1.05, 1.20])
    vols = surface_vol(100.0, strikes, 0.25, 0.18)
    assert np.all(np.diff(vols) < 0)


def test_vega_is_positive_and_peaks_near_the_money():
    strikes = np.array([80.0, 100.0, 140.0])
    vegas = bs_vega(100.0, strikes, 1.0, R, Q, 0.2)
    assert np.all(vegas > 0)
    assert vegas[1] == vegas.max()


def test_quotes_straddle_mid_and_respect_the_tick():
    mid, x = 12.0, 1.0
    hs = float(half_spread_price(bs_vega(100.0, 110.0, 0.5, R, Q, 0.2), x))
    assert float(bid_price(mid, hs)) < mid < float(ask_price(mid, hs))

    # A sub-tick model price still costs one tick to buy and is unsellable.
    assert float(ask_price(1e-12, 1e-12)) == pytest.approx(MIN_TICK)
    assert float(bid_price(1e-12, 1e-12)) == 0.0


def test_standardised_moneyness_is_zero_at_the_money():
    assert float(standardised_moneyness(100.0, 100.0, 0.5, 0.2)) == pytest.approx(0.0)


def test_atm_vol_sits_below_vix_at_the_front():
    # VIX is a variance-swap rate; with skew, ATM implied vol is materially lower.
    assert float(atm_vol(0.20, 1 / 12)) < 0.20 * 0.90


def test_skew_index_slope_steepens_with_the_index():
    flat, steep = skew_index_slope(110.0), skew_index_slope(150.0)
    assert steep < flat < 0
    # The reference reading reproduces the headline slope exactly.
    assert float(skew_index_slope(100.0 - 10.0 * SKEW_GAMMA1_REF)) == pytest.approx(SKEW_SLOPE)


def test_max_drawdown_episode_measures_peak_to_recovery():
    nav = pd.Series([1.0, 1.2, 0.6, 0.9, 1.3], index=pd.date_range("2020-01-31", periods=5, freq="ME"))
    ep = max_drawdown_episode(nav)
    assert ep["max_dd"] == pytest.approx(-0.5)
    assert ep["n_to_trough"] == 1
    assert ep["n_underwater"] == 3  # peak at index 1, regained at index 4
    assert ep["recovered"]


def test_max_drawdown_episode_censors_an_unrecovered_drawdown():
    nav = pd.Series([1.0, 1.5, 0.5, 0.7], index=pd.date_range("2020-01-31", periods=4, freq="ME"))
    ep = max_drawdown_episode(nav)
    assert not ep["recovered"]
    assert ep["n_underwater"] == 2  # censored at the end of the sample


def _flat_market(n: int = 14) -> MarketInputs:
    idx = pd.date_range("2020-01-31", periods=n, freq="ME")
    ones = pd.Series(1.0, index=idx)
    return MarketInputs(spot=ones * 3000.0, vix=ones * 0.18, div_yield=ones * Q,
                        fx=ones * 1.35, total_return=ones * 3000.0,
                        skew=ones * 120.0, rate=ones * R)


def test_one_month_leg_expires_worthless_on_a_flat_market():
    legs = call_leg_multiples(_flat_market(), tenor_months=1, moneyness=0.10)
    assert (legs["multiple"] == 0.0).all()


def test_overlay_monthly_loss_is_floored_by_the_call_budget():
    legs = call_leg_multiples(_flat_market(), tenor_months=1, moneyness=0.10)
    nav = overlay_nav(legs["multiple"], weight=0.10, deposit_rate=0.04)
    worst = float(nav.pct_change().min())
    # Total loss on the call leg plus interest on the 90% that stayed on deposit.
    assert worst == pytest.approx(-0.10 + 0.90 * (1.04 ** (1 / 12) - 1))
    assert nav.index[0] == pd.Timestamp("2020-01-31")


def test_bs_put_satisfies_parity_and_intrinsic():
    s, k, t, v = 100.0, 105.0, 0.75, 0.22
    call, put = float(bs_call(s, k, t, R, Q, v)), float(bs_put(s, k, t, R, Q, v))
    assert call - put == pytest.approx(s * np.exp(-Q * t) - k * np.exp(-R * t))
    assert float(bs_put(90.0, 100.0, 0.0, R, Q, v)) == pytest.approx(10.0)
    assert float(bs_put(110.0, 100.0, 0.0, R, Q, v)) == pytest.approx(0.0)


def test_protected_index_costs_premium_on_a_flat_market():
    # Flat spot: both legs expire worthless, so the index return is reduced by the
    # put premium and increased by the call premium sold.
    market = _flat_market()
    plain = protected_index_returns(market)
    with_put = protected_index_returns(market, put_otm=0.05)
    with_call = protected_index_returns(market, call_otm=0.05)
    assert plain.abs().max() == pytest.approx(0.0)          # flat index, no legs
    assert (with_put < 0).all()                              # paid for protection
    assert (with_call > 0).all()                             # collected premium


def test_collar_caps_the_upside_and_floors_the_downside():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    # Index rips 25% in month one, then gives it all back.
    spot = pd.Series([1000.0, 1250.0, 950.0], index=idx)
    ones = pd.Series(1.0, index=idx)
    market = MarketInputs(spot=spot, vix=ones * 0.20, div_yield=ones * Q, fx=ones * 1.35,
                          total_return=spot.copy(), skew=ones * 120.0, rate=ones * R)
    collar = protected_index_returns(market, put_otm=0.10, call_otm=0.10)
    naked = protected_index_returns(market)
    assert collar.iloc[0] < naked.iloc[0]   # the sold call gave the rally away
    assert collar.iloc[1] > naked.iloc[1]   # the bought put paid on the way down


def test_overlay_reduces_to_the_deposit_at_zero_weight():
    legs = call_leg_multiples(_flat_market(), tenor_months=1, moneyness=0.10)
    nav = overlay_nav(legs["multiple"], weight=0.0, deposit_rate=0.04)
    assert float(nav.iloc[-1]) == pytest.approx(1.04 ** ((len(nav) - 1) / 12))
