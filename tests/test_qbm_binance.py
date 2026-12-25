"""BinanceBroker planning and order placement against a stub exchange — no network, no keys."""
from __future__ import annotations

import ccxt
import pandas as pd
import pytest

from quant_bot_manager.brokers.binance import BinanceBroker

PRICES = {"BTC.p": 100_000.0, "ETH.p": 4_000.0, "BTC.s": 100_000.0}


class StubExchange:
    """The ccxt calls the broker makes; amounts truncate to ``lot`` and raise below one lot, as ccxt does.
    Orders under ``min_cost`` are refused unless reduce-only, as Binance futures does."""

    def __init__(self, *, lot=0.001, positions=(), balance=None, refuse=(), min_cost=5.0):
        self.lot, self.positions, self.balance, self.refuse = lot, list(positions), balance or {}, set(refuse)
        self.min_cost = min_cost
        self.orders: list = []
        self.reduce_only: list = []

    def fetch_positions(self):
        return self.positions

    def fetch_balance(self):
        return self.balance

    def amount_to_precision(self, symbol, amount):
        lots = int(amount / self.lot + 1e-9)
        if lots == 0:
            raise ccxt.InvalidOrder(f"{symbol} amount must be greater than minimum amount precision")
        return str(round(lots * self.lot, 8))

    def market(self, symbol):
        return {"limits": {"cost": {"min": self.min_cost}}}

    def create_order(self, symbol, kind, side, amount, price=None, params=None):
        if symbol in self.refuse:
            raise ccxt.InsufficientFunds("margin is insufficient")
        if (params or {}).get("reduceOnly"):
            self.reduce_only.append(symbol)
        elif amount * PRICES[symbol[:3] + ".p"] < self.min_cost:
            raise ccxt.InvalidOrder("notional must be no smaller than the minimum")
        self.orders.append((side, symbol, amount))


def _broker(fut=None, spot=None) -> BinanceBroker:
    b = BinanceBroker("demo")
    b.fut, b.spot = fut or StubExchange(), spot or StubExchange(lot=0.00001)
    return b


def _long(symbol, contracts):
    return {"symbol": symbol, "contracts": contracts, "side": "long"}


def _short(symbol, contracts):
    return {"symbol": symbol, "contracts": contracts, "side": "short"}


def test_a_leg_whose_target_went_to_zero_is_closed():
    b = _broker(StubExchange(positions=[_short("BTC/USDT:USDT", 0.05)]),
                StubExchange(lot=0.00001, balance={"BTC": {"free": 0.03}}))
    plan = b.build_plan(pd.Series({"BTC.p": 0.0, "BTC.s": 0.0, "ETH.p": 0.0}), 10_000.0, PRICES)
    placed, failed = b.rebalance_to_target(plan)
    assert b.fut.orders == [("buy", "BTC/USDT:USDT", 0.05)]
    assert b.spot.orders == [("sell", "BTC/USDT", 0.03)]
    assert len(placed) == 2 and failed == []


def test_a_delta_below_one_lot_does_not_stop_the_other_legs():
    b = _broker(StubExchange(positions=[_long("BTC/USDT:USDT", 0.010)]))
    # BTC is 0.0005 (50 USDT, above the dust floor) short of target, half a lot
    plan = b.build_plan(pd.Series({"BTC.p": 0.105, "ETH.p": -0.4}), 10_000.0, PRICES)
    placed, failed = b.rebalance_to_target(plan)
    assert placed == [("perp", "sell", "ETH/USDT:USDT", 1.0)] and failed == []


def test_a_refused_order_is_reported_and_the_rest_still_trade():
    b = _broker(StubExchange(refuse=["BTC/USDT:USDT"]))
    plan = b.build_plan(pd.Series({"BTC.p": 0.5, "ETH.p": -0.4}), 10_000.0, PRICES)
    placed, failed = b.rebalance_to_target(plan)
    assert [p[2] for p in placed] == ["ETH/USDT:USDT"]
    assert [f[2] for f in failed] == ["BTC/USDT:USDT"] and "InsufficientFunds" in failed[0][3]


def test_an_unreadable_account_fails_before_any_order():
    class NoBalance(StubExchange):
        def fetch_balance(self):
            raise ccxt.NetworkError("timeout")

    b = _broker(spot=NoBalance())
    plan = b.build_plan(pd.Series({"BTC.p": -0.5, "BTC.s": 0.5}), 10_000.0, PRICES)
    with pytest.raises(ccxt.NetworkError):
        b.rebalance_to_target(plan)
    assert b.fut.orders == []


@pytest.mark.parametrize("targets, prices", [({"BTC.p": 0.0}, {}), ({"BTC.p": float("nan")}, PRICES)])
def test_a_leg_without_price_or_weight_fails_the_plan(targets, prices):
    with pytest.raises(ValueError, match="BTC.p"):
        _broker().build_plan(pd.Series(targets), 10_000.0, prices)


def test_live_needs_the_env_confirmation_and_both_venues(monkeypatch):
    def no_exchange(*_a, **_k):
        raise AssertionError("connect() must refuse before it builds an exchange client")

    monkeypatch.setattr(ccxt, "binance", no_exchange)            # a regression here must not reach a live endpoint
    monkeypatch.setattr(ccxt, "binanceusdm", no_exchange)
    for k in ("SPOT_KEY", "SPOT_SECRET", "FUT_KEY", "FUT_SECRET"):
        monkeypatch.delenv(f"BINANCE_{k}", raising=False)
    monkeypatch.delenv("CONFIRM_LIVE", raising=False)
    with pytest.raises(RuntimeError, match="LIVE refused"):
        BinanceBroker("live").connect()
    monkeypatch.setenv("CONFIRM_LIVE", "YES")
    monkeypatch.setenv("BINANCE_FUT_KEY", "not-a-key")
    monkeypatch.setenv("BINANCE_FUT_SECRET", "not-a-key")
    with pytest.raises(RuntimeError, match="both venues"):      # futures alone would be half a hedge
        BinanceBroker("live").connect()


def test_the_last_lot_of_a_perp_can_be_closed_below_the_order_minimum():
    b = _broker(StubExchange(positions=[_short("ETH/USDT:USDT", 0.004)], min_cost=100.0))     # 16 USDT left
    plan = b.build_plan(pd.Series({"ETH.p": 0.0}), 10_000.0, PRICES)
    assert b.rebalance_to_target(plan) == ([("perp", "buy", "ETH/USDT:USDT", 0.004)], [])
    assert b.fut.reduce_only == ["ETH/USDT:USDT"]


def test_a_top_up_below_the_venue_minimum_is_left_alone_and_a_flip_is_not_reduce_only():
    b = _broker(StubExchange(positions=[_long("ETH/USDT:USDT", 1.0), _short("BTC/USDT:USDT", 0.01)], min_cost=100.0))
    plan = b.build_plan(pd.Series({"ETH.p": 0.408, "BTC.p": 0.1}), 10_000.0, PRICES)          # +80 USDT; flip
    assert b.rebalance_to_target(plan) == ([("perp", "buy", "BTC/USDT:USDT", 0.02)], [])
    assert b.fut.reduce_only == []


def test_a_capital_that_lot_sizes_would_leave_half_hedged_is_untradable():
    b = _broker(StubExchange(min_cost=100.0))
    hedge = pd.Series({"BTC.s": 0.15, "BTC.p": -0.15})
    small, enough = (b.untradable(b.build_plan(hedge, c, PRICES), c) for c in (500.0, 10_000.0))
    assert [x.split()[0] for x in small] == ["BTC.p"] and enough == []


def test_a_flip_below_the_order_minimum_at_least_closes_the_position():
    b = _broker(StubExchange(positions=[_long("ETH/USDT:USDT", 0.01)], min_cost=100.0))       # +40 USDT
    plan = b.build_plan(pd.Series({"ETH.p": -0.003}), 10_000.0, PRICES)                       # target -30
    assert b.rebalance_to_target(plan) == ([("perp", "sell", "ETH/USDT:USDT", 0.01)], [])
    assert b.fut.reduce_only == ["ETH/USDT:USDT"]
