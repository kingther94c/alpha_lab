"""Binance broker (ccxt) for the execution leg — spot + USD-M futures.

Environments: ``demo`` (demo-*.binance.com via ccxt enableDemoTrading — current mock venue),
``testnet`` (legacy spot testnet + futures-testnet via manual URL), ``live`` (real money, gated).
Spot legs (``.s``) are long-only on the spot account; perp legs (``.p``) trade USD-M futures.
"""
from __future__ import annotations

import os

import ccxt
import pandas as pd

from quant_bot_manager.brokers.base import Broker
from quant_bot_manager.core.config import EPS

SPOT_SYM = {"BTC.s": "BTC/USDT", "ETH.s": "ETH/USDT"}
PERP_SYM = {"BTC.p": "BTC/USDT:USDT", "ETH.p": "ETH/USDT:USDT",
            "SOL.p": "SOL/USDT:USDT", "BNB.p": "BNB/USDT:USDT"}


class BinanceBroker(Broker):
    name = "binance"

    def __init__(self, mode: str = "demo"):
        if mode not in ("demo", "testnet", "live"):
            raise ValueError(f"mode must be demo/testnet/live, got {mode!r}")
        self.mode = mode
        self.spot = None
        self.fut = None

    # -- connection ---------------------------------------------------------
    def connect(self) -> None:
        if self.mode == "demo":
            dk, ds = os.environ.get("BINANCE_DEMO_KEY"), os.environ.get("BINANCE_DEMO_SECRET")
            if not (dk and ds):
                raise RuntimeError("no BINANCE_DEMO_KEY/SECRET in .env")
            self.spot = ccxt.binance({"apiKey": dk, "secret": ds, "enableRateLimit": True})
            self.spot.enableDemoTrading(True)
            self.fut = ccxt.binanceusdm({"apiKey": dk, "secret": ds, "enableRateLimit": True})
            self.fut.enableDemoTrading(True)
        else:
            live = self.mode == "live"
            if live and os.environ.get("CONFIRM_LIVE") != "YES":
                raise RuntimeError("LIVE refused: set CONFIRM_LIVE=YES to trade real money")
            pfx = "BINANCE_" + ("" if live else "TESTNET_")
            sk, ss = os.environ.get(pfx + "SPOT_KEY"), os.environ.get(pfx + "SPOT_SECRET")
            fk, fs = os.environ.get(pfx + "FUT_KEY"), os.environ.get(pfx + "FUT_SECRET")
            if not (sk and ss and fk and fs):   # one venue alone would trade half of a spot/perp hedge
                raise RuntimeError(f"need both venues' keys in .env ({pfx}SPOT_KEY/SECRET and {pfx}FUT_KEY/SECRET)")
            self.spot = ccxt.binance({"apiKey": sk, "secret": ss, "enableRateLimit": True})
            self.fut = ccxt.binanceusdm({"apiKey": fk, "secret": fs, "enableRateLimit": True})
            if not live:  # ccxt deprecated binanceusdm sandbox; point its URLs at the futures testnet.
                self.spot.set_sandbox_mode(True)
                for kk, uu in list(self.fut.urls["api"].items()):
                    if isinstance(uu, str) and "fapi.binance.com" in uu:
                        self.fut.urls["api"][kk] = uu.replace("fapi.binance.com", "testnet.binancefuture.com")
        self.fut.load_markets()
        self.spot.load_markets()

    # -- pricing / planning -------------------------------------------------
    def public_prices(self, legs: list[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        try:
            sp = ccxt.binance({"enableRateLimit": True})
            for lg in [x for x in legs if x in SPOT_SYM]:
                out[lg] = float(sp.fetch_ticker(SPOT_SYM[lg])["last"])
            fu = ccxt.binanceusdm({"enableRateLimit": True})
            for lg in [x for x in legs if x in PERP_SYM]:
                out[lg] = float(fu.fetch_ticker(PERP_SYM[lg])["last"])
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] public price fetch failed ({type(e).__name__}: {e}); using last close.")
        return out

    def build_plan(self, targets: pd.Series, capital: float, prices: dict[str, float]) -> pd.DataFrame:
        rows = []
        for leg, w in targets.items():
            if not prices.get(leg):               # dropping the leg would leave its old position in place
                raise ValueError(f"no price for {leg}")
            if pd.isna(w):
                raise ValueError(f"no target weight for {leg}")
            w = 0.0 if abs(w) < EPS else float(w)
            notional = w * capital
            rows.append({"leg": leg, "venue": "spot" if leg.endswith(".s") else "perp",
                         "symbol": SPOT_SYM.get(leg) or PERP_SYM.get(leg), "weight": w,
                         "side": "BUY" if w > 0 else "SELL" if w < 0 else "FLAT", "price": prices[leg],
                         "notional_usdt": notional, "qty": notional / prices[leg]})
        return pd.DataFrame(rows)

    # -- execution ----------------------------------------------------------
    DUST = 20.0           # USDT; a smaller difference from target is left alone
    MAX_LOT_ERROR = 0.10  # x capital, all legs together: further from target than this, lot sizes make the plan
                          # untradable. Not tighter: a refused plan leaves yesterday's positions in place.

    def _min_notional(self, ex, symbol: str) -> float:
        """Smallest order worth sending: the venue's own minimum, or the dust floor if that is higher."""
        venue_min = ((ex.market(symbol).get("limits") or {}).get("cost") or {}).get("min")
        return max(self.DUST, float(venue_min or 0.0))

    def untradable(self, plan: pd.DataFrame, capital: float) -> list[str]:
        out, error = [], 0.0
        for _, r in plan.iterrows():
            ex = self.fut if r.venue == "perp" else self.spot
            reachable = self._round_to_lot(ex, r.symbol, abs(r.qty)) if r.qty else 0.0
            if reachable * r.price < self._min_notional(ex, r.symbol):
                reachable = 0.0
            short = (abs(r.qty) - reachable) * r.price
            error += short
            if short > 0.01 * capital:
                out.append(f"{r.leg} wants {abs(r.notional_usdt):,.0f} USDT, can hold {reachable * r.price:,.0f}")
        return out if error > self.MAX_LOT_ERROR * capital else []

    def rebalance_to_target(self, plan: pd.DataFrame, *, from_flat: bool = False) -> tuple[list[tuple], list[tuple]]:
        placed: list[tuple] = []
        failed: list[tuple] = []
        if plan.empty:
            return placed, failed

        # Read both accounts before the first order, so a failed read can't leave half a rebalance behind.
        cur = {} if from_flat else {
            p["symbol"]: float(p.get("contracts") or 0) * (1 if p.get("side") == "long" else -1)
            for p in self.fut.fetch_positions()}
        bal = {} if from_flat else self.spot.fetch_balance()

        for _, r in plan.iterrows():
            if r.venue == "perp":
                ex, have = self.fut, cur.get(r.symbol, 0.0)
            else:
                ex, have = self.spot, float((bal.get(r.symbol.split("/")[0]) or {}).get("free", 0) or 0)
            delta = r.qty - have
            # A perp order that only shrinks the position is sent reduce-only: it can't overshoot into the
            # other side, and Binance waives the minimum notional for it, so a small rest can be closed.
            shrinks = r.venue == "perp" and have * delta < 0 and abs(delta) <= abs(have)
            floor = 0.0 if shrinks and r.qty == 0 else self.DUST if shrinks else self._min_notional(ex, r.symbol)
            side = "buy" if delta > 0 else "sell"
            try:                                              # one bad leg must not abort the rebalance
                amt = self._round_to_lot(ex, r.symbol, abs(delta))
                if r.venue == "perp" and have * r.qty < 0 and amt * r.price < floor:
                    amt, shrinks, floor = abs(have), True, 0.0       # too small to flip: at least close it
                if amt <= 0 or amt * r.price < floor:         # as close to target as an order can get
                    continue
                ex.create_order(r.symbol, "market", side, amt, None, {"reduceOnly": True} if shrinks else {})
                placed.append((r.venue, side, r.symbol, amt))
            except Exception as e:   # noqa: BLE001
                reason = f"{type(e).__name__}: {str(e)[:90]}"
                failed.append((r.venue, side, r.symbol, reason))
                print(f"  [warn] {r.venue} {side} {r.symbol} {abs(delta):.6g} failed: {reason}")
        return placed, failed

    @staticmethod
    def _round_to_lot(ex, symbol: str, amount: float) -> float:
        """``amount`` truncated to the venue's lot size; 0.0 if it is less than one lot (ccxt raises)."""
        try:
            return float(ex.amount_to_precision(symbol, amount))
        except ccxt.InvalidOrder:
            return 0.0

    # -- monitoring ---------------------------------------------------------
    def mark_to_market(self) -> tuple[float, float, float]:
        fb = self.fut.fetch_balance()
        fe = float(fb.get("info", {}).get("totalMarginBalance") or fb["total"].get("USDT", 0))
        sb = self.spot.fetch_balance()["total"]
        tk = self.spot.fetch_tickers(["BTC/USDT", "ETH/USDT"])
        se = (sb.get("USDT", 0) or 0) + (sb.get("USDC", 0) or 0) \
            + (sb.get("BTC", 0) or 0) * tk["BTC/USDT"]["last"] + (sb.get("ETH", 0) or 0) * tk["ETH/USDT"]["last"]
        return fe + se, fe, se

    def positions_snapshot(self) -> dict:
        out = {"perp": [], "spot": {}}
        try:
            for p in self.fut.fetch_positions():
                c = float(p.get("contracts") or 0)
                if c:
                    out["perp"].append({"symbol": p["symbol"], "side": p.get("side"), "contracts": c,
                                        "notional": float(p.get("notional") or 0),
                                        "uPnl": float(p.get("unrealizedPnl") or 0), "entry": p.get("entryPrice")})
            b = self.spot.fetch_balance()["total"]
            out["spot"] = {a: round(float(v), 6) for a, v in b.items() if v and a in ("BTC", "ETH", "USDT", "USDC")}
        except Exception as e:  # noqa: BLE001
            out["error"] = str(e)[:100]
        return out
