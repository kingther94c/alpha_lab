"""The live P7 feed refuses missing or stale inputs instead of carrying them forward (stub ccxt / Yahoo)."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from quant_bot_manager.strategies import p7_crypto_book as p7

TODAY = pd.Timestamp(dt.datetime.now(dt.UTC).date(), tz="UTC")


def _install(monkeypatch, *, missing_close=None, funding_lag=0, hyg_lag=1, history=200, feed_lag=0):
    days = pd.date_range(TODAY - pd.Timedelta(days=history), TODAY - pd.Timedelta(days=feed_lag), freq="D")

    class Ex:
        def __init__(self, *_):
            pass

        def fetch_ohlcv(self, sym, *_, **__):
            keep = [d for d in days if not (sym == missing_close and d >= TODAY - pd.Timedelta(days=1))]
            return [[int(d.timestamp() * 1000), 0, 0, 0, 100.0 + i % 7, 0] for i, d in enumerate(keep)]

        def fetch_funding_rate_history(self, *_, **__):
            stamps = pd.date_range(days[0], TODAY - pd.Timedelta(days=funding_lag), freq="8h")
            return [{"timestamp": int(t.timestamp() * 1000), "fundingRate": 1e-4} for t in stamps]

    monkeypatch.setattr(p7.ccxt, "binance", Ex)
    monkeypatch.setattr(p7.ccxt, "binanceusdm", Ex)
    naive = days.tz_localize(None)
    hyg = pd.DataFrame({"HYG": 80.0}, index=naive[naive <= (TODAY - pd.Timedelta(days=hyg_lag)).tz_localize(None)])
    monkeypatch.setattr(p7, "load_prices", lambda *a, **k: hyg)


def test_a_fresh_feed_ends_yesterday(monkeypatch):
    _install(monkeypatch, hyg_lag=4)                     # HYG four days old: a long weekend is fine
    bd = p7.build_live_bookdata()
    assert bd.grid[-1] == TODAY - pd.Timedelta(days=1) and bd.prices.notna().all().all()


@pytest.mark.parametrize("fault, name", [
    ({"missing_close": "ETH/USDT"}, "ETH.s close"),
    ({"funding_lag": 5}, "funding"),
    ({"hyg_lag": 14}, "HYG"),
    ({"feed_lag": 4}, "4 days|3 days"),                  # every input equally old: still not yesterday
    ({"history": 40}, "days of history"),                # a 50-day average would silently read as "short"
])
def test_a_missing_or_stale_input_raises(monkeypatch, fault, name):
    _install(monkeypatch, **fault)
    with pytest.raises(RuntimeError, match=name):
        p7.build_live_bookdata()
