"""European option pricing and a modelled SPX implied-vol surface.

There is no 30-year history of traded SPX option quotes in this repo, so any
long-horizon option study has to *model* prices. This module does that
explicitly rather than hiding it: Black-Scholes on top of a VIX-anchored ATM
term structure plus a static equity smile, and a separate transaction-cost
model (relative spread + minimum tick + per-contract commission) that is what
actually decides whether a far-OTM option was tradeable at all.

Every number produced downstream is conditional on these assumptions. Treat the
surface parameters as the main sensitivity axis of any result, not as facts.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

Array = np.ndarray | float

# --- ATM level ------------------------------------------------------------
ATM_VIX_RATIO = 0.806
"""sigma_ATM(30d) / VIX.

VIX is a variance-swap rate, not an at-the-money implied vol; with equity skew it
sits well above ATM, so anchoring sigma_ATM on VIX directly overprices every
option. This ratio is fitted so that a model replication of the CBOE PUT index
(cash-secured monthly ATM put write, real traded prices, 1996-2026) reproduces
its realised return: the fit lands at 0.806 with subsample values of 0.76-0.85.

It is a reduced-form calibration of the *whole* monthly month-end pipeline, so it
also absorbs roll-timing differences — not a claim about true ATM implied vol.
"""

# --- ATM term structure (mean-reverting variance) -------------------------
LONG_RUN_VOL = 0.2346
"""Long-run ATM vol the term structure reverts to.

Fitted jointly with ``VAR_KAPPA`` on ATM-adjusted VIX / VIX3M / VIX6M (2008-2026);
reproduces the observed 3M and 6M means to within 0.1 vol points.
"""

VAR_KAPPA = 1.149
"""Variance mean-reversion speed, in 1/years. Half-life ~7 months."""

# --- Smile in standardised log-moneyness ----------------------------------
SKEW_SLOPE = -0.21
"""Mean d(vol ratio)/d(sd of log-moneyness). Negative: OTM calls trade below ATM.

No traded OTM-call series exists to pin this level, so it stays a judgement call
and remains the single largest source of model risk in anything built on this
surface. Only its *time variation* is data-driven, via ``skew_index_slope``.
"""

SKEW_GAMMA1_REF = -2.51
"""Reference risk-neutral skewness the slope above corresponds to.

Sample mean of ``(100 - SKEW) / 10`` over 1997-2026, held as a constant so the
mapping does not depend on the backtest window.
"""

SKEW_CURV = 0.045
"""Quadratic term; flattens the far wing instead of driving vol negative."""

SKEW_X_MAX = 3.0
"""Standardised-moneyness clip. Beyond ~3sd the quoted wing stops steepening."""

VOL_RATIO_BOUNDS = (0.70, 1.60)
"""Floor/cap on sigma(K,T) / sigma_ATM(T)."""

# --- Microstructure -------------------------------------------------------
MIN_TICK = 0.05
"""Minimum quotable SPX option price, in index points."""

SPREAD_BASE_VOLPTS = 0.15
"""Half-spread quoted in vol points at the money. SPX ATM markets are ~0.3 wide."""

SPREAD_VOLPTS_PER_SD = 0.12
"""Extra half-spread vol points per sd of log-moneyness — the wings quote wider."""

SPREAD_VOLPTS_CAP = 1.0
"""Cap on the half-spread in vol points."""

MULTIPLIER = 100.0
"""SPX contract multiplier (USD per index point)."""

COMMISSION_PER_CONTRACT = 1.0
"""USD per contract, charged on entry and on a pre-expiry exit."""


def bs_call(
    spot: Array,
    strike: Array,
    t: Array,
    rate: Array,
    div_yield: Array,
    vol: Array,
) -> Array:
    """Black-Scholes price of a European call, in the units of ``spot``.

    ``t`` is in years; ``t <= 0`` returns intrinsic value. ``rate`` and
    ``div_yield`` are continuously compounded.
    """
    spot, strike, t = np.asarray(spot, float), np.asarray(strike, float), np.asarray(t, float)
    rate, div_yield, vol = np.asarray(rate, float), np.asarray(div_yield, float), np.asarray(vol, float)

    intrinsic = np.maximum(spot - strike, 0.0)
    live = (t > 0) & (vol > 0)
    t_safe = np.where(live, t, 1.0)
    vol_safe = np.where(live, vol, 1.0)

    sqrt_t = np.sqrt(t_safe)
    d1 = (np.log(spot / strike) + (rate - div_yield + 0.5 * vol_safe**2) * t_safe) / (vol_safe * sqrt_t)
    d2 = d1 - vol_safe * sqrt_t
    priced = spot * np.exp(-div_yield * t_safe) * ndtr(d1) - strike * np.exp(-rate * t_safe) * ndtr(d2)
    return np.where(live, priced, intrinsic)


def bs_put(
    spot: Array,
    strike: Array,
    t: Array,
    rate: Array,
    div_yield: Array,
    vol: Array,
) -> Array:
    """European put, via put-call parity off ``bs_call``."""
    call = bs_call(spot, strike, t, rate, div_yield, vol)
    t = np.asarray(t, float)
    return call - np.asarray(spot, float) * np.exp(-np.asarray(div_yield, float) * t) \
        + np.asarray(strike, float) * np.exp(-np.asarray(rate, float) * t)


def skew_index_slope(skew_index: Array, *, base: float = SKEW_SLOPE, ref: float = SKEW_GAMMA1_REF) -> Array:
    """Smile slope implied by the CBOE SKEW index, scaled to ``base`` on average.

    ``SKEW = 100 - 10 * gamma1``, so the index is a direct read on the
    risk-neutral skewness of 30-day SPX returns. Taking the full third-order
    (Backus-Foresi-Wu) slope ``gamma1 / 6`` would overstate the *call* wing,
    which is much flatter than the put wing the index is dominated by — so only
    the time variation is taken from the data and the level stays at ``base``.
    """
    gamma1 = (100.0 - np.asarray(skew_index, float)) / 10.0
    return base * gamma1 / ref


def atm_vol(
    vix: Array,
    t: Array,
    *,
    long_run_vol: float = LONG_RUN_VOL,
    kappa: float = VAR_KAPPA,
    vix_ratio: float = ATM_VIX_RATIO,
) -> Array:
    """ATM implied vol at maturity ``t`` (years), anchored on spot VIX.

    Uses the mean-reverting-variance term structure
    ``V(T) = theta + (v0 - theta) * (1 - exp(-kT)) / (kT)``, with the
    instantaneous variance taken as ``(vix_ratio * VIX)**2`` rather than
    ``VIX**2`` — see ``ATM_VIX_RATIO``. Calm VIX therefore implies an
    upward-sloping term structure and crisis VIX an inverted one, as observed.
    """
    vix, t = np.asarray(vix, float) * vix_ratio, np.asarray(t, float)
    theta = long_run_vol**2
    kt = np.maximum(kappa * t, 1e-8)
    decay = (1.0 - np.exp(-kt)) / kt
    var = theta + (vix**2 - theta) * decay
    return np.sqrt(np.maximum(var, 1e-8))


def standardised_moneyness(spot: Array, strike: Array, t: Array, sigma_atm: Array) -> Array:
    """``ln(K/S) / (sigma_atm * sqrt(t))`` — log-moneyness in sd units.

    Standardising by ``sigma*sqrt(t)`` is what makes one static smile usable
    across the 1M/3M/12M tenors compared here.
    """
    spot, strike, t = np.asarray(spot, float), np.asarray(strike, float), np.asarray(t, float)
    denom = np.maximum(np.asarray(sigma_atm, float) * np.sqrt(np.maximum(t, 1e-8)), 1e-8)
    return np.log(strike / spot) / denom


def smile_vol(
    sigma_atm: Array,
    x: Array,
    *,
    slope: float = SKEW_SLOPE,
    curv: float = SKEW_CURV,
    x_max: float = SKEW_X_MAX,
    bounds: tuple[float, float] = VOL_RATIO_BOUNDS,
) -> Array:
    """Apply the static equity smile to an ATM vol at standardised moneyness ``x``.

    Equity index calls trade *below* ATM vol, so ignoring this (pricing OTM
    calls off VIX directly) systematically overstates what the call costs.
    """
    xc = np.clip(np.asarray(x, float), -x_max, x_max)
    ratio = np.clip(1.0 + slope * xc + curv * xc**2, *bounds)
    return np.asarray(sigma_atm, float) * ratio


def surface_vol(
    spot: Array,
    strike: Array,
    t: Array,
    vix: Array,
    *,
    long_run_vol: float = LONG_RUN_VOL,
    kappa: float = VAR_KAPPA,
    vix_ratio: float = ATM_VIX_RATIO,
    **smile_kwargs,
) -> Array:
    """Implied vol for ``(K, T)`` from spot VIX: term structure then smile."""
    sigma_atm = atm_vol(vix, t, long_run_vol=long_run_vol, kappa=kappa, vix_ratio=vix_ratio)
    x = standardised_moneyness(spot, strike, t, sigma_atm)
    return smile_vol(sigma_atm, x, **smile_kwargs)


def bs_vega(
    spot: Array,
    strike: Array,
    t: Array,
    rate: Array,
    div_yield: Array,
    vol: Array,
) -> Array:
    """Sensitivity to a 1.00 change in vol (i.e. 100 vol points), in spot units."""
    spot, strike, t = np.asarray(spot, float), np.asarray(strike, float), np.asarray(t, float)
    rate, div_yield, vol = np.asarray(rate, float), np.asarray(div_yield, float), np.asarray(vol, float)

    live = (t > 0) & (vol > 0)
    t_safe, vol_safe = np.where(live, t, 1.0), np.where(live, vol, 1.0)
    sqrt_t = np.sqrt(t_safe)
    d1 = (np.log(spot / strike) + (rate - div_yield + 0.5 * vol_safe**2) * t_safe) / (vol_safe * sqrt_t)
    pdf = np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)
    return np.where(live, spot * np.exp(-div_yield * t_safe) * pdf * sqrt_t, 0.0)


def half_spread_volpts(
    x: Array,
    *,
    base: float = SPREAD_BASE_VOLPTS,
    per_sd: float = SPREAD_VOLPTS_PER_SD,
    cap: float = SPREAD_VOLPTS_CAP,
) -> Array:
    """Half bid-ask spread quoted in *vol points*, widening into the wings."""
    return np.minimum(base + per_sd * np.abs(np.asarray(x, float)), cap)


def half_spread_price(vega: Array, x: Array, *, min_tick: float = MIN_TICK, **kwargs) -> Array:
    """Half-spread in index points: vega x quoted vol width, floored at half a tick.

    Quoting in vol terms is how SPX markets actually work, and it is the only
    way one parameter set stays sane across 1M and 12M: a fixed *percentage* of
    premium is far too wide for a 450-point LEAP and far too tight for a
    1-point wing.
    """
    volpts = half_spread_volpts(x, **kwargs)
    return np.maximum(np.asarray(vega, float) * volpts / 100.0, min_tick / 2.0)


def ask_price(mid: Array, half_spread: Array, *, min_tick: float = MIN_TICK) -> Array:
    """Ask you actually pay, floored at the minimum quotable tick.

    The tick floor is the whole story for far-OTM short-dated calls: a model
    price of 1e-18 index points is still quoted 0.05, so the leverage you can
    buy is capped by what the exchange can quote rather than by the model.
    """
    return np.maximum(np.asarray(mid, float) + np.asarray(half_spread, float), min_tick)


def bid_price(mid: Array, half_spread: Array, *, min_tick: float = MIN_TICK) -> Array:
    """Bid you actually receive; zero when the mark is below one tick."""
    quoted = np.asarray(mid, float) - np.asarray(half_spread, float)
    return np.where(quoted >= min_tick, quoted, 0.0)
