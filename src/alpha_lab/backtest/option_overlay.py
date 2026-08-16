"""Cash-deposit + rolled OTM index call overlay ("principal-protected" shape).

Each month-end the portfolio is rebalanced constant-mix: ``weight`` of current
wealth buys OTM S&P 500 calls of a fixed tenor, the rest sits in a USD deposit.
One month later the call leg is sold (or cash-settled at expiry) and the whole
thing is rebalanced again, so the option budget scales with wealth.

Option prices are modelled, not observed — see ``alpha_lab.analytics.options``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_lab.analytics.options import (
    COMMISSION_PER_CONTRACT,
    MIN_TICK,
    MULTIPLIER,
    SKEW_SLOPE,
    ask_price,
    atm_vol,
    bid_price,
    bs_call,
    bs_put,
    bs_vega,
    half_spread_price,
    skew_index_slope,
    standardised_moneyness,
    surface_vol,
)
from alpha_lab.analytics.returns import max_drawdown_episode


@dataclass(frozen=True)
class MarketInputs:
    """Month-end market state driving the overlay. All series share one index."""

    spot: pd.Series
    """S&P 500 price index level."""
    vix: pd.Series
    """Spot VIX as a decimal (0.15, not 15)."""
    div_yield: pd.Series
    """Continuously-compounded S&P dividend yield."""
    fx: pd.Series
    """SGD per USD."""
    total_return: pd.Series
    """S&P 500 total-return index — benchmark only, the options are on price."""
    skew: pd.Series
    """CBOE SKEW index, driving the time variation of the smile slope."""
    rate: pd.Series
    """Continuously-compounded USD risk-free rate, for pricing only.

    Deliberately separate from the deposit rate: options were priced off the
    rates that actually prevailed, whatever the cash leg is assumed to earn.
    """


def load_market_inputs(years: int = 30, *, history_start: str = "1994-01-01") -> MarketInputs:
    """Assemble month-end SPX / VIX / dividend yield / SGD-USD for the last ``years``.

    Extra history before the window is pulled so the trailing-12m dividend yield
    is defined on the first backtest month. The partial current month is dropped
    — ``resample("ME")`` would otherwise stamp mid-month data as a month-end.
    """
    from alpha_lab.data.loaders.fred import discount_rate_to_daily_rate, load_series
    from alpha_lab.data.loaders.yfinance import load_prices

    px = load_prices(["^GSPC", "^VIX", "^SP500TR", "^SKEW"], start=history_start, auto_adjust=False)
    fred = load_series(["DEXSIUS", "DTB3"], start=history_start)
    rate_cc = np.log1p(discount_rate_to_daily_rate(fred["DTB3"].dropna())) * 365.0

    monthly = pd.concat(
        {
            "spot": px["^GSPC"].dropna().resample("ME").last(),
            "vix": px["^VIX"].dropna().resample("ME").last() / 100.0,
            "total_return": px["^SP500TR"].dropna().resample("ME").last(),
            "skew": px["^SKEW"].dropna().resample("ME").last(),
            "fx": fred["DEXSIUS"].dropna().resample("ME").last(),
            "rate": rate_cc.resample("ME").last(),
        },
        axis=1,
    ).dropna()

    last_complete = px["^GSPC"].dropna().index[-1].to_period("M").start_time - pd.Timedelta(days=1)
    monthly = monthly.loc[: last_complete + pd.offsets.MonthEnd(0)]

    div = (np.log(monthly["total_return"]).diff(12) - np.log(monthly["spot"]).diff(12)).clip(0.005, 0.05)

    window = monthly.loc[monthly.index[-1] - pd.DateOffset(years=years):]
    return MarketInputs(
        spot=monthly["spot"].loc[window.index],
        vix=monthly["vix"].loc[window.index],
        div_yield=div.loc[window.index],
        fx=monthly["fx"].loc[window.index],
        total_return=monthly["total_return"].loc[window.index],
        skew=monthly["skew"].loc[window.index],
        rate=monthly["rate"].loc[window.index],
    )


def call_leg_multiples(
    market: MarketInputs,
    *,
    tenor_months: int,
    moneyness: float,
    spread_scale: float = 1.0,
    vol_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Gross multiple on money put into the call leg, one row per holding month.

    Buys a ``moneyness``-OTM call struck off spot at each month-end, sells it a
    month later at the modelled bid (or settles intrinsic at expiry). The
    returned ``multiple`` is net proceeds / net cost, so it already carries the
    bid-ask, the minimum-tick floor and both commissions.

    Options are priced off ``market.rate`` — the risk-free rate that actually
    prevailed — not off whatever the cash leg is assumed to earn.

    ``spread_scale`` and ``vol_kwargs`` (smile parameters) exist so the two
    dominant modelling assumptions can be stressed rather than trusted.
    """
    vol_kwargs = vol_kwargs or {}
    # The standardising vol must use the same term structure as the pricing vol.
    term_kwargs = {k: v for k, v in vol_kwargs.items()
                   if k in ("long_run_vol", "kappa", "vix_ratio")}
    slope_base = vol_kwargs.pop("slope", None)
    dates = market.spot.index
    rows = []

    for i in range(len(dates) - 1):
        t0, t1 = dates[i], dates[i + 1]
        j = i + tenor_months
        expiry = dates[j] if j < len(dates) else t0 + pd.offsets.BMonthEnd(tenor_months)
        years_in = (expiry - t0).days / 365.0
        years_left = max((expiry - t1).days / 365.0, 0.0)

        spot0, vix0, q0 = float(market.spot.iloc[i]), float(market.vix.iloc[i]), float(market.div_yield.iloc[i])
        r0 = float(market.rate.iloc[i])
        # The smile steepens and flattens with the market's own skew reading.
        kw_in = {**vol_kwargs, "slope": float(skew_index_slope(
            market.skew.iloc[i], **({"base": slope_base} if slope_base is not None else {})))}
        strike = spot0 * (1.0 + moneyness)

        x_in = float(standardised_moneyness(spot0, strike, years_in, atm_vol(vix0, years_in, **term_kwargs)))
        vol_in = float(surface_vol(spot0, strike, years_in, vix0, **kw_in))
        mid_in = float(bs_call(spot0, strike, years_in, r0, q0, vol_in))
        hs_in = spread_scale * float(half_spread_price(bs_vega(spot0, strike, years_in, r0, q0, vol_in), x_in))
        ask = float(ask_price(mid_in, hs_in))
        cost = ask * MULTIPLIER + COMMISSION_PER_CONTRACT

        spot1, vix1 = float(market.spot.iloc[i + 1]), float(market.vix.iloc[i + 1])
        q1, r1 = float(market.div_yield.iloc[i + 1]), float(market.rate.iloc[i + 1])
        if years_left <= 0.0:
            mid_out = max(spot1 - strike, 0.0)
            proceeds = mid_out * MULTIPLIER
        else:
            kw_out = {**vol_kwargs, "slope": float(skew_index_slope(
                market.skew.iloc[i + 1], **({"base": slope_base} if slope_base is not None else {})))}
            x_out = float(standardised_moneyness(
                spot1, strike, years_left, atm_vol(vix1, years_left, **term_kwargs)))
            vol_out = float(surface_vol(spot1, strike, years_left, vix1, **kw_out))
            mid_out = float(bs_call(spot1, strike, years_left, r1, q1, vol_out))
            hs_out = spread_scale * float(
                half_spread_price(bs_vega(spot1, strike, years_left, r1, q1, vol_out), x_out))
            bid = float(bid_price(mid_out, hs_out))
            proceeds = max(bid * MULTIPLIER - COMMISSION_PER_CONTRACT, 0.0) if bid > 0 else 0.0

        # A model price below one tick means the fill is fiction driven by the
        # tick floor — and that such a strike was very likely never listed.
        untradeable = mid_in + hs_in < MIN_TICK
        rows.append({
            "entry": t0,
            "exit": t1,
            "strike": strike,
            "mid_in": mid_in,
            "ask": ask,
            "multiple": proceeds / cost,
            # Frictionless benchmark: mid-to-mid, no spread, no commission. The
            # gap to `multiple` is the entire cost of running this monthly, and
            # it is meaningless once the entry mid is sub-tick noise.
            "multiple_gross": float("nan") if untradeable else mid_out / mid_in,
            "untradeable": untradeable,
        })

    return pd.DataFrame(rows).set_index("exit")


def overlay_nav(
    multiples: pd.Series,
    *,
    weight: float,
    deposit_rate: float,
    start_nav: float = 1.0,
) -> pd.Series:
    """Constant-mix NAV in USD: ``weight`` in calls, the rest at ``deposit_rate``.

    Monthly return is ``(1 - w) * r_m + w * (multiple - 1)``; the option leg is
    fully consumed each month, so the floor on a single month is ``-w`` plus
    deposit interest.
    """
    monthly_deposit = (1.0 + deposit_rate) ** (1.0 / 12.0) - 1.0
    step = (1.0 - weight) * (1.0 + monthly_deposit) + weight * multiples
    nav = step.cumprod() * start_nav
    first = multiples.index[0] - pd.offsets.MonthEnd(1)
    return pd.concat([pd.Series([start_nav], index=[first]), nav])


def _episode_stats(nav: pd.Series, label: str) -> dict:
    ep = max_drawdown_episode(nav)
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    total = float(nav.iloc[-1] / nav.iloc[0])
    return {
        f"maxdd_{label}": ep["max_dd"],
        f"ddlen_{label}": ep["n_underwater"],
        f"ddrecovered_{label}": ep["recovered"],
        f"ddpeak_{label}": ep["peak"],
        f"ddtrough_{label}": ep["trough"],
        f"cagr_{label}": total ** (1.0 / years) - 1.0,
        f"terminal_{label}": total,
    }


def run_grid(
    market: MarketInputs,
    *,
    tenors: list[int],
    moneyness: list[float],
    weights: list[float],
    deposit_rate: float = 0.04,
    **leg_kwargs,
) -> pd.DataFrame:
    """Backtest every (tenor, moneyness, weight) cell; one tidy row per cell.

    Reports drawdown twice: ``usd`` on the USD NAV, ``sgd`` on the same NAV
    translated at the historical SGD/USD rate — the SGD investor eats the
    currency move on top of the strategy.

    ``deposit_rate`` is the cash leg only; the option leg is priced off the
    historical risk-free rate carried on ``market``.
    """
    rows = []

    for tenor in tenors:
        for m in moneyness:
            legs = call_leg_multiples(market, tenor_months=tenor, moneyness=m, **leg_kwargs)
            mult = legs["multiple"]
            for w in weights:
                nav_usd = overlay_nav(mult, weight=w, deposit_rate=deposit_rate)
                fx = market.fx.reindex(nav_usd.index).ffill()
                nav_sgd = nav_usd * fx / fx.iloc[0]

                row = {"tenor": tenor, "moneyness": m, "weight": w,
                       "n_months": len(mult),
                       "hit_rate": float((mult > 1.0).mean()),
                       "wipeout_rate": float((mult == 0.0).mean()),
                       "untradeable_rate": float(legs["untradeable"].mean()),
                       "mean_multiple": float(mult.mean()),
                       "mean_multiple_gross": float(legs["multiple_gross"].mean())}
                row.update(_episode_stats(nav_usd, "usd"))
                row.update(_episode_stats(nav_sgd, "sgd"))
                rows.append(row)

    return pd.DataFrame(rows)


def ppn_participation(
    market: MarketInputs,
    *,
    horizon_years: float,
    deposit_rate: float,
    moneyness: float = 0.0,
    price_at_deposit_rate: bool = False,
    deposit_fraction: float | None = None,
) -> pd.Series:
    """Upside participation a principal-protected note could quote each month-end.

    The classic structure: park ``(1+r)^-N`` of capital so it accretes back to
    par, and spend the rest — the carry, and nothing more — on one call held to
    maturity. Participation is that budget divided by the call's cost, so it
    rises with the horizon (more carry to spend) and falls with implied vol.

    This is the same trade as the monthly-rolled overlay with one difference
    that dominates everything: the time value is bought once, not twelve times
    a year.

    ``price_at_deposit_rate`` discounts the option at ``deposit_rate`` too. Set
    it whenever ``deposit_rate`` is an assumption rather than a market rate:
    funding the budget at 4% while pricing the call off a 2.3% market rate takes
    the carry without paying the forward it implies, and flatters participation
    by roughly forty points at a five-year horizon.

    ``deposit_fraction`` pins the split directly instead of deriving it from the
    horizon: 0.96 spends 4% of capital on the option and leaves 96% to accrete
    to 99.84% over a year, so the floor is 0.16% below par rather than exactly
    at it — the cost of spending the interest a year before it is earned.
    """
    if deposit_fraction is None:
        deposit_fraction = (1.0 + deposit_rate) ** -horizon_years
    budget = 1.0 - deposit_fraction
    forced_rate = float(np.log1p(deposit_rate)) if price_at_deposit_rate else None
    out = {}
    for t in market.spot.index:
        spot, strike = float(market.spot[t]), float(market.spot[t]) * (1.0 + moneyness)
        r = forced_rate if forced_rate is not None else float(market.rate[t])
        q, vix = float(market.div_yield[t]), float(market.vix[t])
        vol = float(surface_vol(spot, strike, horizon_years, vix,
                                slope=float(skew_index_slope(market.skew[t]))))
        x = float(standardised_moneyness(spot, strike, horizon_years, atm_vol(vix, horizon_years)))
        hs = float(half_spread_price(bs_vega(spot, strike, horizon_years, r, q, vol), x))
        cost = float(ask_price(float(bs_call(spot, strike, horizon_years, r, q, vol)), hs)) / spot
        out[t] = budget / cost
    return pd.Series(out)


def structure_quote(
    market: MarketInputs,
    date,
    legs: tuple[tuple[str, float, float], ...],
    *,
    horizon_years: float,
    price_at_rate: float | None = None,
) -> tuple[float, dict[float, float]]:
    """Net entry cost and expiry payoff kinks for a multi-leg structure.

    ``legs`` are ``(kind, quantity, strike_offset)`` triples — ``kind`` is
    ``"call"`` or ``"put"``, quantity is signed (negative is short), and the
    strike is ``spot * (1 + offset)``. Everything is expressed per unit of index
    notional, so a cost of 0.085 means 8.5% of spot.

    Longs pay the ask and shorts receive the bid, so the spread is charged in
    the direction that hurts, whichever way the leg points.
    """
    spot = float(market.spot[date])
    q, vix, skew = float(market.div_yield[date]), float(market.vix[date]), float(market.skew[date])
    rate = float(market.rate[date]) if price_at_rate is None else price_at_rate
    slope = float(skew_index_slope(skew))

    cost = 0.0
    for kind, qty, offset in legs:
        strike = spot * (1.0 + offset)
        vol = float(surface_vol(spot, strike, horizon_years, vix, slope=slope))
        x = float(standardised_moneyness(spot, strike, horizon_years, atm_vol(vix, horizon_years)))
        hs = float(half_spread_price(bs_vega(spot, strike, horizon_years, rate, q, vol), x))
        price = bs_call if kind == "call" else bs_put
        mid = float(price(spot, strike, horizon_years, rate, q, vol))
        fill = float(ask_price(mid, hs)) if qty > 0 else max(float(bid_price(mid, hs)), 0.0)
        cost += qty * fill / spot

    def payoff(index_return: float) -> float:
        end = 1.0 + index_return
        total = 0.0
        for kind, qty, offset in legs:
            k = 1.0 + offset
            total += qty * (max(end - k, 0.0) if kind == "call" else max(k - end, 0.0))
        return total

    # Piecewise linear, so the extremes and the kinks bracket every turning point.
    kinks = {r: payoff(r) for r in
             [-1.0, 3.0, 0.0] + [offset for _, _, offset in legs]}
    return cost, kinks


def structured_note_returns(
    market: MarketInputs,
    legs: tuple[tuple[str, float, float], ...],
    *,
    deposit_rate: float,
    horizon_years: float = 1.0,
    price_at_deposit_rate: bool = True,
) -> pd.DataFrame:
    """Annual returns of a deposit plus an option structure sized to risk only the carry.

    The position is scaled so the *worst possible* outcome leaves the portfolio
    exactly flat on the year: whatever the structure can lose at its worst, the
    deposit's interest exactly covers. That is the whole constraint, and it is
    what makes wildly different shapes comparable — each one is spending the
    same risk budget, just buying a different payoff with it.

    Returns one row per annual reset with the size, cost and realised return.
    """
    forced = float(np.log1p(deposit_rate)) if price_at_deposit_rate else None
    idx = market.spot.index
    step = int(round(horizon_years * 12))
    rows = []
    for i in range(0, len(idx) - step, step):
        t0, t1 = idx[i], idx[i + step]
        cost, kinks = structure_quote(market, t0, legs, horizon_years=horizon_years,
                                      price_at_rate=forced)
        worst = min(kinks.values())
        growth = (1.0 + deposit_rate) ** horizon_years
        # Solve (1 - N*cost)*growth - 1 + N*worst = 0 for N.
        denom = cost * growth - worst
        if denom <= 1e-9:
            continue  # structure cannot lose — no budget constraint binds
        size = (growth - 1.0) / denom
        move = float(market.spot[t1] / market.spot[t0]) - 1.0
        end = 1.0 + move
        realised = sum(qty * (max(end - (1 + off), 0.0) if kind == "call" else max((1 + off) - end, 0.0))
                       for kind, qty, off in legs)
        rows.append({
            "start": t0, "end": t1, "size": size, "cost": cost,
            "budget spent": size * cost, "index move": move,
            "return": (1.0 - size * cost) * growth - 1.0 + size * realised,
        })
    return pd.DataFrame(rows).set_index("start")


def structured_cohort_outcomes(
    market: MarketInputs,
    legs: tuple[tuple[str, float, float], ...],
    *,
    deposit_rate: float,
    horizon_years: float,
    price_at_deposit_rate: bool = True,
) -> pd.DataFrame:
    """Every overlapping start month for a note held to maturity, annualised.

    Non-overlapping resets waste most of a 30-year sample once the horizon is
    several years long — six windows tells you nothing. Overlapping cohorts use
    every start date; they are not independent, so read the spread as a range of
    experience rather than a confidence interval.
    """
    forced = float(np.log1p(deposit_rate)) if price_at_deposit_rate else None
    idx = market.spot.index
    step = int(round(horizon_years * 12))
    growth = (1.0 + deposit_rate) ** horizon_years
    rows = []
    for i in range(len(idx) - step):
        t0, t1 = idx[i], idx[i + step]
        cost, kinks = structure_quote(market, t0, legs, horizon_years=horizon_years,
                                      price_at_rate=forced)
        denom = cost * growth - min(kinks.values())
        if denom <= 1e-9:
            continue
        size = (growth - 1.0) / denom
        move = float(market.spot[t1] / market.spot[t0]) - 1.0
        end = 1.0 + move
        realised = sum(q * (max(end - (1 + o), 0.0) if k == "call" else max((1 + o) - end, 0.0))
                       for k, q, o in legs)
        total = (1.0 - size * cost) * growth + size * realised
        rows.append({
            "start": t0, "end": t1, "size": size, "index move": move,
            "multiple usd": total,
            "multiple sgd": total * float(market.fx[t1] / market.fx[t0]),
            "annualised usd": total ** (1.0 / horizon_years) - 1.0,
            "deposit": growth,
        })
    return pd.DataFrame(rows).set_index("start")


def solve_buffer_cap(
    market: MarketInputs,
    date,
    *,
    buffer: float,
    protect_from: float = 0.0,
    horizon_years: float = 1.0,
    spread_scale: float = 1.0,
    max_cap: float = 2.0,
    vol_kwargs: dict | None = None,
) -> float:
    """Cap a defined-outcome (buffer) fund could offer for a given downside buffer.

    A buffer fund holds the index synthetically and wraps it in
    ``+(1-protect_from) put  -(1-buffer) put  -cap call``. The package must cost
    exactly the capital, which pins the cap: deeper protection means less premium
    left over, so a lower cap. Dividends are forgone (the exposure is synthetic),
    and that forgone yield is a real part of what pays for the protection.

    ``protect_from`` is where protection *starts*: 0 for a plain buffer, 0.05 for
    the "deep" and "ultra" funds that leave the first 5% of loss with the holder.

    Returns the cap as a fractional index move, or 0.0 if no cap can fund it.
    """
    spot = float(market.spot[date])
    q, r = float(market.div_yield[date]), float(market.rate[date])
    vix, skew = float(market.vix[date]), float(market.skew[date])
    vol_kwargs = dict(vol_kwargs or {})
    slope = float(skew_index_slope(skew, base=vol_kwargs.pop("slope_base", SKEW_SLOPE)))
    t = horizon_years

    def quote(kind: str, offset: float, side: str) -> float:
        strike = spot * (1.0 + offset)
        vol = float(surface_vol(spot, strike, t, vix, slope=slope, **vol_kwargs))
        x = float(standardised_moneyness(spot, strike, t, atm_vol(vix, t)))
        hs = spread_scale * float(half_spread_price(bs_vega(spot, strike, t, r, q, vol), x))
        mid = float((bs_call if kind == "call" else bs_put)(spot, strike, t, r, q, vol))
        return (float(ask_price(mid, hs)) if side == "buy" else max(float(bid_price(mid, hs)), 0.0)) / spot

    # Premium the sold cap call has to raise, from the zero-cost condition.
    target = np.exp(-q * t) + quote("put", -protect_from, "buy") - 1.0
    if buffer < 1.0:
        target -= quote("put", -buffer, "sell")
    if target <= 0.0:
        return 0.0

    lo, hi = 0.0, max_cap
    for _ in range(60):
        mid_cap = 0.5 * (lo + hi)
        if quote("call", mid_cap, "sell") > target:
            lo = mid_cap          # call still too rich, push the strike further out
        else:
            hi = mid_cap
    return 0.5 * (lo + hi)


def buffer_payoff(move: float, *, cap: float, buffer: float, protect_from: float = 0.0) -> float:
    """Defined-outcome payoff on an index price move over one outcome period."""
    if move >= 0.0:
        return min(move, cap)
    if move >= -protect_from:
        return move                      # first slice of loss is not protected
    if move >= -buffer:
        return -protect_from             # inside the protected window
    return move + (buffer - protect_from)


def buffer_fund_outcomes(
    market: MarketInputs,
    *,
    buffer: float,
    protect_from: float = 0.0,
    horizon_years: float = 1.0,
    fee: float = 0.0,
    spread_scale: float = 1.0,
    dates=None,
    vol_kwargs: dict | None = None,
    cap_haircut: float = 1.0,
) -> pd.DataFrame:
    """Outcome-period returns of a buffer fund, one row per start date.

    ``dates`` restricts to specific reset dates (for replicating a real fund);
    the default walks every overlapping start in the sample.

    ``cap_haircut`` scales the solved cap. Validation against 36 outcome periods
    where real funds ran past their cap shows the model overstates caps by about
    17% (mean 15.7% modelled against 13.0% observed), because a single symmetric
    smile cannot be steep enough on the put wing and flat enough on the call wing
    at the same time. Passing the measured ratio corrects a known bias rather
    than pretending it is not there.
    """
    idx = market.spot.index
    step = int(round(horizon_years * 12))
    starts = ([(t, idx[idx.get_loc(t) + step]) for t in dates
               if idx.get_loc(t) + step < len(idx)]
              if dates is not None else
              [(idx[i], idx[i + step]) for i in range(len(idx) - step)])
    rows = []
    for t0, t1 in starts:
        cap = cap_haircut * solve_buffer_cap(
            market, t0, buffer=buffer, protect_from=protect_from,
            horizon_years=horizon_years, spread_scale=spread_scale, vol_kwargs=vol_kwargs)
        move = float(market.spot[t1] / market.spot[t0]) - 1.0
        payoff = buffer_payoff(move, cap=cap, buffer=buffer,
                               protect_from=protect_from) - fee * horizon_years
        rows.append({"start": t0, "end": t1, "cap": cap, "index move": move,
                     "return usd": payoff,
                     "return sgd": (1 + payoff) * float(market.fx[t1] / market.fx[t0]) - 1})
    return pd.DataFrame(rows).set_index("start")


def ppn_cohort_outcomes(
    market: MarketInputs,
    *,
    horizon_years: int,
    deposit_rate: float,
    moneyness: float = 0.0,
    price_at_deposit_rate: bool = False,
) -> pd.DataFrame:
    """Terminal outcome of a note started at each month-end and held to maturity.

    A note's floor only binds at maturity — mid-life it marks below par — so the
    honest statistic for a hold-to-maturity product is the terminal multiple,
    not a marked drawdown. Columns are USD and SGD multiples for the note, the
    deposit it was funded from, and the index it tracked.
    """
    part = ppn_participation(market, horizon_years=horizon_years, deposit_rate=deposit_rate,
                             moneyness=moneyness, price_at_deposit_rate=price_at_deposit_rate)
    step = horizon_years * 12
    idx = market.spot.index
    rows = []
    for i in range(len(idx) - step):
        t0, t1 = idx[i], idx[i + step]
        index_move = float(market.spot[t1] / market.spot[t0]) - 1.0
        fx_move = float(market.fx[t1] / market.fx[t0])
        note = 1.0 + float(part[t0]) * max(index_move - moneyness, 0.0)
        rows.append({
            "start": t0, "end": t1,
            "participation": float(part[t0]),
            "index price move": index_move,
            "note USD": note,
            "note SGD": note * fx_move,
            "deposit USD": (1.0 + deposit_rate) ** horizon_years,
            "deposit SGD": (1.0 + deposit_rate) ** horizon_years * fx_move,
            "index TR SGD": float(market.total_return[t1] / market.total_return[t0]) * fx_move,
        })
    return pd.DataFrame(rows).set_index("start")


def cppi_returns(
    index_returns: pd.Series,
    cash_returns: pd.Series,
    *,
    multiplier: float = 4.0,
    max_drawdown: float = 0.10,
) -> pd.Series:
    """Drawdown-constrained CPPI: hold ``m`` x the cushion above a ratcheting floor.

    The floor tracks ``(1 - max_drawdown)`` of the running high-water mark, so
    the constraint is a drawdown limit rather than a maturity guarantee. No
    options, so no variance risk premium to pay — the cost is instead that a
    fast enough fall can gap through the floor, and that a de-risked portfolio
    participates less in the rebound.
    """
    value, peak, out = 1.0, 1.0, {}
    for t in index_returns.index:
        floor = (1.0 - max_drawdown) * peak
        exposure = float(np.clip(multiplier * max(value - floor, 0.0) / value, 0.0, 1.0))
        step = exposure * float(index_returns[t]) + (1.0 - exposure) * float(cash_returns[t])
        value *= 1.0 + step
        peak = max(peak, value)
        out[t] = step
    return pd.Series(out)


def protected_index_returns(
    market: MarketInputs,
    *,
    put_otm: float | None = None,
    call_otm: float | None = None,
    tenor_months: int = 1,
    spread_scale: float = 1.0,
) -> pd.Series:
    """Monthly USD returns of the index plus a bought put and/or a sold call.

    ``put_otm=0.05`` buys a strike 5% below spot; ``call_otm=0.05`` sells one 5%
    above. Both together are a collar — the sold call funds the bought put,
    which is the only way an option overlay stops fighting the variance risk
    premium. Legs are struck off spot each month-end and settled or marked one
    month later, on the same surface and cost model as the call grid.
    """
    idx = market.spot.index
    out = {}
    for i in range(len(idx) - 1):
        t0, t1 = idx[i], idx[i + 1]
        j = i + tenor_months
        expiry = idx[j] if j < len(idx) else t0 + pd.offsets.BMonthEnd(tenor_months)
        years_in = (expiry - t0).days / 365.0
        years_left = max((expiry - t1).days / 365.0, 0.0)

        spot0, spot1 = float(market.spot.iloc[i]), float(market.spot.iloc[i + 1])
        vix0, vix1 = float(market.vix.iloc[i]), float(market.vix.iloc[i + 1])
        q0, q1 = float(market.div_yield.iloc[i]), float(market.div_yield.iloc[i + 1])
        r0, r1 = float(market.rate.iloc[i]), float(market.rate.iloc[i + 1])
        slope0 = float(skew_index_slope(market.skew.iloc[i]))
        slope1 = float(skew_index_slope(market.skew.iloc[i + 1]))

        pnl = float(market.total_return.iloc[i + 1] / market.total_return.iloc[i]) - 1.0

        for otm, is_put in ((put_otm, True), (call_otm, False)):
            if otm is None:
                continue
            strike = spot0 * (1.0 - otm if is_put else 1.0 + otm)
            price = bs_put if is_put else bs_call

            x0 = float(standardised_moneyness(spot0, strike, years_in, atm_vol(vix0, years_in)))
            vol0 = float(surface_vol(spot0, strike, years_in, vix0, slope=slope0))
            mid0 = float(price(spot0, strike, years_in, r0, q0, vol0))
            hs0 = spread_scale * float(half_spread_price(bs_vega(spot0, strike, years_in, r0, q0, vol0), x0))

            if years_left <= 0.0:
                mid1 = max(strike - spot1, 0.0) if is_put else max(spot1 - strike, 0.0)
                hs1 = 0.0  # cash settlement, nothing to cross
            else:
                x1 = float(standardised_moneyness(spot1, strike, years_left, atm_vol(vix1, years_left)))
                vol1 = float(surface_vol(spot1, strike, years_left, vix1, slope=slope1))
                mid1 = float(price(spot1, strike, years_left, r1, q1, vol1))
                hs1 = spread_scale * float(
                    half_spread_price(bs_vega(spot1, strike, years_left, r1, q1, vol1), x1))

            # Long the put (pay ask, sell at bid); short the call (receive bid, buy back at ask).
            entry, exit_ = (mid0 + hs0, max(mid1 - hs1, 0.0)) if is_put else (mid0 - hs0, mid1 + hs1)
            pnl += (exit_ - entry) / spot0 * (1.0 if is_put else -1.0)

        out[t1] = pnl
    return pd.Series(out)


def cboe_write_replication(market: MarketInputs, indices: pd.DataFrame) -> pd.DataFrame:
    """Reprice the CBOE BXM and PUT indices off the same surface, and compare.

    Both indices are built from actually traded SPX option prices, so they are
    the only external check available on a modelled surface. BXM writes the
    first strike *above* the forward and rolls in a settlement auction, so it
    carries drag unrelated to the vol level; PUT is a clean cash-secured ATM
    write and is the one that pins the ATM anchor.

    ``indices`` must carry month-end ``bxm`` and ``put`` columns.
    """
    idx = market.spot.index.intersection(indices.index)
    rows = {}
    for kind in ("put", "bxm"):
        model, real = {}, indices[kind].reindex(idx).pct_change().dropna()
        for i in range(len(idx) - 1):
            t0, t1 = idx[i], idx[i + 1]
            years = (t1 - t0).days / 365.0
            spot0, spot1 = float(market.spot[t0]), float(market.spot[t1])
            r0, q0 = float(market.rate[t0]), float(market.div_yield[t0])
            vol = float(surface_vol(spot0, spot0, years, float(market.vix[t0]),
                                    slope=float(skew_index_slope(market.skew[t0]))))
            hs = float(half_spread_price(bs_vega(spot0, spot0, years, r0, q0, vol), 0.0))
            call = float(bs_call(spot0, spot0, years, r0, q0, vol))
            if kind == "bxm":  # long index, short one ATM call
                index_leg = float(market.total_return[t1] / market.total_return[t0]) - 1.0
                model[t1] = index_leg + (call - hs - max(spot1 - spot0, 0.0)) / spot0
            else:  # cash-secured short ATM put, via parity
                put = call - spot0 * np.exp(-q0 * years) + spot0 * np.exp(-r0 * years)
                model[t1] = (1 + r0) ** years - 1 + (put - hs - max(spot0 - spot1, 0.0)) / spot0
        model = pd.Series(model).reindex(real.index).dropna()
        real = real.reindex(model.index)
        span = (model.index[-1] - model.index[0]).days / 365.25
        rows[kind.upper()] = {
            "model CAGR": float((1 + model).prod()) ** (1 / span) - 1,
            "actual CAGR": float((1 + real).prod()) ** (1 / span) - 1,
            "corr": float(model.corr(real)),
            "tracking error": float((model - real).std()) * np.sqrt(12),
        }
    out = pd.DataFrame(rows).T
    out["gap"] = out["model CAGR"] - out["actual CAGR"]
    return out[["actual CAGR", "model CAGR", "gap", "corr", "tracking error"]]


def format_cell(maxdd: float, length: int, recovered: bool) -> str:
    """``-42.1% (37m)`` — a trailing ``+`` marks a drawdown still underwater."""
    return f"{maxdd:.1%} ({length}m{'' if recovered else '+'})"


def _pct_labels(values) -> list[str]:
    """Percent labels keeping enough precision to stay distinct.

    Carry-scale budgets sit at 0.33% and 0.5%; rounding those to whole percent
    collapses different rows onto the same label.
    """
    vals = list(values)
    for places in (0, 1, 2):
        labels = [f"{v:.{places}%}" for v in vals]
        if len(set(labels)) == len(labels):
            return labels
    return [f"{v:.3%}" for v in vals]


def grid_table(grid: pd.DataFrame, tenor: int, *, currency: str = "sgd") -> pd.DataFrame:
    """Pivot one tenor into the MaxDD(length) grid: rows=weight, cols=moneyness."""
    sub = grid[grid["tenor"] == tenor]
    cells = sub.apply(
        lambda r: format_cell(r[f"maxdd_{currency}"], r[f"ddlen_{currency}"], r[f"ddrecovered_{currency}"]),
        axis=1,
    )
    out = sub.assign(cell=cells).pivot(index="weight", columns="moneyness", values="cell")
    out.index = _pct_labels(out.index)
    out.columns = _pct_labels(out.columns)
    out.index.name = "call budget"
    out.columns.name = "OTM"
    return out


def metric_table(grid: pd.DataFrame, tenor: int, metric: str, *, fmt: str = "{:.1%}") -> pd.DataFrame:
    """Same grid layout for any scalar column (CAGR, terminal multiple, ...)."""
    sub = grid[grid["tenor"] == tenor]
    out = sub.pivot(index="weight", columns="moneyness", values=metric).map(fmt.format)
    out.index = _pct_labels(out.index)
    out.columns = _pct_labels(out.columns)
    out.index.name = "call budget"
    out.columns.name = "OTM"
    return out
