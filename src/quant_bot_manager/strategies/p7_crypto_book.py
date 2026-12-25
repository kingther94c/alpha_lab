"""P7 multi-strategy book — the research↔execution handoff.

Wraps the research strategy ``alpha_lab.strategies.crypto_book`` into a live target-weight
function for a Bot. Market data comes from the live Binance API (ccxt, daily, leak-safe through
*yesterday's* close) since the Vision archives the backtest uses lag ~1 month. The signal logic
itself is unchanged research code — that is the whole point of the two-leg split.
"""
from __future__ import annotations

import datetime as dt

import ccxt
import pandas as pd

from alpha_lab.data.align import daily_to_grid
from alpha_lab.data.loaders.fred import TBILL_FALLBACK, TBILL_FALLBACK_DEFAULT
from alpha_lab.data.loaders.yfinance import load_prices
from alpha_lab.strategies import crypto_book as cb

PERP_CCXT = {"BTC.p": "BTC/USDT:USDT", "ETH.p": "ETH/USDT:USDT",
             "SOL.p": "SOL/USDT:USDT", "BNB.p": "BNB/USDT:USDT"}
SPOT_CCXT = {"BTC.s": "BTC/USDT", "ETH.s": "ETH/USDT"}
# How far each input may lag the last closed crypto day. Inputs are forward-filled onto the grid, so
# without this check an outage would look like a flat market (or, for HYG, like a risk-off signal).
MAX_LAG_DAYS = {"close": 0, "funding": 1, "HYG": 5}      # HYG: a long weekend
MIN_HISTORY_DAYS = 60    # the longest window is 50 days; a shorter history reads as "below the average"


def _require_usable(name: str, x: pd.Series, yesterday: pd.Timestamp, max_lag: int) -> None:
    """Raise if an input is missing, ends more than ``max_lag`` days before ``yesterday``, or is too short."""
    x = x.dropna()
    if x.empty:
        raise RuntimeError(f"feed: no {name} data")
    first, last = (t.tz_localize("UTC") if t.tzinfo is None else t for t in (x.index.min(), x.index.max()))
    lag = (yesterday - last.normalize()).days
    if lag > max_lag:
        raise RuntimeError(f"feed: {name} is {lag} days behind (last {last.date()}, need {yesterday.date()})")
    if (yesterday - first).days < MIN_HISTORY_DAYS:
        raise RuntimeError(f"feed: {name} starts {first.date()}, less than {MIN_HISTORY_DAYS} days of history")


def build_live_bookdata(lookback_days: int = 420) -> cb.BookData:
    """A crypto_book.BookData built from live Binance API data (daily, through yesterday)."""
    spot_ex = ccxt.binance({"enableRateLimit": True})
    fut_ex = ccxt.binanceusdm({"enableRateLimit": True})

    def closes(ex, sym):
        d = ex.fetch_ohlcv(sym, "1d", limit=lookback_days)
        return pd.Series({pd.Timestamp(r[0], unit="ms", tz="UTC").normalize(): float(r[4]) for r in d})

    perp_close = pd.DataFrame({leg: closes(fut_ex, s) for leg, s in PERP_CCXT.items()})
    spot_close = pd.DataFrame({leg: closes(spot_ex, s) for leg, s in SPOT_CCXT.items()})
    grid = perp_close.index.union(spot_close.index)
    today = pd.Timestamp(dt.datetime.now(dt.UTC).date(), tz="UTC")
    yesterday = today - pd.Timedelta(days=1)
    grid = grid[grid < today]                                    # drop today's forming bar -> leak-safe
    for panel in (spot_close, perp_close):
        for leg in panel:
            _require_usable(f"{leg} close", panel[leg].reindex(grid), yesterday, MAX_LAG_DAYS["close"])
    perp_close, spot_close = perp_close.reindex(grid).ffill(), spot_close.reindex(grid).ffill()
    prices = pd.concat([spot_close, perp_close], axis=1)

    def funding_hist(sym):
        d = fut_ex.fetch_funding_rate_history(sym, limit=1000)
        return pd.Series({pd.Timestamp(r["timestamp"], unit="ms", tz="UTC"): float(r["fundingRate"]) for r in d})

    funding = pd.DataFrame({leg: funding_hist(s) for leg, s in PERP_CCXT.items()}).sort_index()
    for leg in funding:
        _require_usable(f"{leg} funding", funding[leg], yesterday, MAX_LAG_DAYS["funding"])
    df_fund = cb._daily_funding(funding, grid)

    hyg_px = load_prices("HYG", str(grid.min().date()), None)["HYG"]
    _require_usable("HYG", hyg_px, yesterday, MAX_LAG_DAYS["HYG"])
    hyg = daily_to_grid(hyg_px, grid)

    naive = grid.tz_localize(None).normalize()
    rf_daily = pd.Series([TBILL_FALLBACK.get(d.year, TBILL_FALLBACK_DEFAULT) / 365 for d in naive],
                         index=grid).astype(float)
    return cb.BookData(grid=grid, perp_close=perp_close, spot_close=spot_close, funding=funding,
                       df_fund=df_fund, hyg=hyg, rf_daily=rf_daily, prices=prices,
                       rf_source="fallback", macro_source="yfinance HYG (live)")


def latest_targets(method: str = "equal_capital", *, feed=build_live_bookdata):
    """Return (target_weights: Series, asof: Timestamp, last_px: dict) for execution today.

    Satisfies the ``protocols.Strategy`` shape ``(method) -> (targets, asof, last_px)``. ``feed``
    is the injectable ``protocols.Feed`` (defaults to the live Binance loader above); the registry
    binds a named feed here so the same signal logic can run off live or replay data.
    """
    bd = feed()
    tgt = cb.latest_target_weights(bd, method=method)
    last_px = {**{lg: float(bd.spot_close[lg].iloc[-1]) for lg in SPOT_CCXT if lg in bd.spot_close},
               **{lg: float(bd.perp_close[lg].iloc[-1]) for lg in PERP_CCXT if lg in bd.perp_close}}
    return tgt, bd.grid.max(), last_px
