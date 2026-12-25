"""Broker interface — the execution-venue contract a Bot trades through.

A Broker turns a *plan* (per-leg target orders) into fills on a venue and reports
positions / equity. Keep concrete venues (Binance, ...) behind this so the runner and
UI never depend on a specific exchange SDK.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Broker(ABC):
    name: str
    mode: str = "demo"      # demo | testnet | live — the environment this broker trades in

    @abstractmethod
    def connect(self) -> None:
        """Authenticate / select environment (demo / testnet / live). Raises if keys missing."""

    @abstractmethod
    def public_prices(self, legs: list[str]) -> dict[str, float]:
        """Current mid prices for the given legs (no auth needed), for notional sizing."""

    @abstractmethod
    def build_plan(self, targets: pd.Series, capital: float, prices: dict[str, float]) -> pd.DataFrame:
        """Translate target weights -> a plan (columns: leg, venue, symbol, side, price, notional_usdt, qty).

        One row per leg in ``targets``, *including* zero-weight legs (``qty`` 0): the plan states the
        position to hold, so a leg whose target went to zero must be in it to be closed. Raises if a
        leg has no price.
        """

    def untradable(self, plan: pd.DataFrame, capital: float) -> list[str]:
        """Legs whose lot size or order minimum keeps them materially off target at this capital.

        The runner refuses such a plan before the first order: trading the other legs would leave
        half a hedge. Default: every size is tradable.
        """
        return []

    @abstractmethod
    def rebalance_to_target(self, plan: pd.DataFrame, *, from_flat: bool = False) -> tuple[list[tuple], list[tuple]]:
        """Market-order current positions toward the plan.

        Returns ``(placed, failed)``: placed orders as (venue, side, symbol, amount), and orders the
        venue refused as (venue, side, symbol, reason). A leg already at target is in neither.
        """

    @abstractmethod
    def mark_to_market(self) -> tuple[float, float, float]:
        """(total_equity, futures_equity, spot_equity) in USDT."""

    @abstractmethod
    def positions_snapshot(self) -> dict:
        """Serializable snapshot of current positions/balances for monitoring."""
