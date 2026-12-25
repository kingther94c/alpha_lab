"""yfinance-backed price loader.

Free, rate-limited, fine as a default for ETFs / FX / futures proxies.
Swap in a better source later by adding another module alongside this one.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from alpha_lab.data import snapshot as snap


def load_prices(
    tickers: list[str] | str,
    start: str,
    end: str | None = None,
    *,
    field: str = "Close",
    auto_adjust: bool = True,
    snapshot: str | None = None,
) -> pd.DataFrame:
    """Download a wide DataFrame of prices (index=date, columns=ticker).

    Parameters
    ----------
    tickers : one or more Yahoo tickers (e.g. ``"SPY"`` or ``["SPY", "IEF"]``).
    start, end : ISO date strings. ``end=None`` means "up to today".
    field : which OHLCV field to keep. Defaults to ``"Close"``; with
        ``auto_adjust=True`` (default) this is split/dividend-adjusted.
    auto_adjust : passed through to yfinance.
    snapshot : name of a data snapshot (see :mod:`alpha_lab.data.snapshot`). When given,
        each ticker's full history is read from that snapshot — downloaded and stored on
        first use — so reruns see identical prices and need no network. ``None``
        downloads live, and adjusted prices then drift from one day to the next.

    Returns
    -------
    DataFrame with a DatetimeIndex and one column per ticker, sorted by ticker. Raises if a
    ticker has no data at all.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    if snapshot is not None:
        return _from_snapshot(tickers, start, end, field, auto_adjust, snapshot)
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
        group_by="column",
    )
    # Single ticker returns flat columns; multi-ticker returns a MultiIndex
    # with (field, ticker).
    if raw.empty:
        prices = pd.DataFrame()
    elif isinstance(raw.columns, pd.MultiIndex):
        prices = raw[field]
    else:
        prices = raw[[field]].rename(columns={field: tickers[0]})
    empty = [t for t in tickers if t not in prices or prices[t].isna().all()]
    if empty:
        raise ValueError(f"no data for {empty} from {start} to {end or 'today'} (delisted, misspelt, or Yahoo is down)")

    return prices.sort_index(axis=1).dropna(how="all")


def _from_snapshot(
    tickers: list[str], start: str, end: str | None, field: str, auto_adjust: bool, snapshot: str
) -> pd.DataFrame:
    """Serve ``load_prices`` from a snapshot, fetching full history for tickers it lacks."""
    suffix = "adj" if auto_adjust else "raw"
    frames = {t: snap.read(snapshot, "yfinance", f"{t}__{suffix}") for t in tickers}
    missing = [t for t, f in frames.items() if f is None]
    if missing:
        raw = yf.download(
            missing, period="max", auto_adjust=auto_adjust, progress=False, group_by="column"
        )
        raw = raw[raw.index < pd.Timestamp.now("UTC").tz_localize(None).normalize()]   # today's bar is unfinished
        for t in missing:
            one = raw.xs(t, axis=1, level=1) if isinstance(raw.columns, pd.MultiIndex) else raw
            frames[t] = snap.write(snapshot, "yfinance", f"{t}__{suffix}", one.dropna(how="all"))

    prices = pd.concat({t: f[field] for t, f in frames.items()}, axis=1, sort=True)
    prices.columns.name = "Ticker"
    keep = prices.index >= pd.Timestamp(start)
    if end is not None:
        keep &= prices.index < pd.Timestamp(end)      # yfinance treats ``end`` as exclusive
    return prices.loc[keep].sort_index(axis=1).dropna(how="all")
