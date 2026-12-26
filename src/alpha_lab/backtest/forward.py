"""Forward record: what frozen rules decided, written down before the outcome was known.

Every month each rule's target weights are appended to a ledger that is committed to git. A decision earns from the first market
close **after** it was recorded, so a late or repeated run cannot use what it already knows. Nothing here places orders.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_lab.analytics.returns import drawdown, sharpe
from alpha_lab.backtest.evaluation import excess_returns
from alpha_lab.data.calendars import rebalance_dates
from alpha_lab.strategies.industry_momentum import industry_momentum_weights
from alpha_lab.strategies.tactical import (
    BONDS,
    REGIONS,
    RESOURCES,
    always_held_weights,
    timing_weights,
)

COLUMNS = ["asof", "recorded_at", "code", "rule", "asset", "weight"]
TACTICAL = tuple(dict.fromkeys([*REGIONS, *RESOURCES, *BONDS]))
INDUSTRY_FUNDS = ("XLU", "XLP", "XLE", "XLB", "XLI", "XLK", "XLV", "XLF", "XLY", "SMH", "IGV", "IYZ", "IYR", "IBB", "OIH", "XOP", "IYT", "PBJ", "PEJ", "PPA",
                  "KIE", "KBE", "XHB", "IHE", "IHI", "IHF", "IAI", "GDX", "XME", "SLX", "XRT")


@dataclass(frozen=True)
class Rule:
    """A frozen rule. ``decide`` maps daily prices and the daily cash rate, both up to a month-end, to that day's weights."""

    decide: Callable[[pd.DataFrame, pd.Series], pd.Series]
    status: str                       # verdict of its study
    bps: float = 5.0                  # one-way cost
    short_fee: float = 0.0            # a year


def _mix(**weights: float) -> Callable[[pd.DataFrame, pd.Series], pd.Series]:
    return lambda prices, cash: pd.Series(weights)


def _month_ends(prices: pd.DataFrame, cash: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    rows = rebalance_dates(prices.index, "ME")
    return prices[list(TACTICAL)].loc[rows], (1 + cash).cumprod().loc[rows]


def _combined(prices: pd.DataFrame, cash: pd.Series) -> pd.Series:
    return timing_weights(*_month_ends(prices, cash))["combined"].iloc[-1]


def _always_held(prices: pd.DataFrame, cash: pd.Series) -> pd.Series:
    return always_held_weights(_month_ends(prices, cash)[0])["combined"].iloc[-1]


def _core_plus_combined(prices: pd.DataFrame, cash: pd.Series) -> pd.Series:
    return (0.5 * _combined(prices, cash)).add(pd.Series({"SPY": 0.8, "TLT": 0.2}), fill_value=0.0)


def _industry_momentum(prices: pd.DataFrame, cash: pd.Series) -> pd.Series:
    over_cash = prices.pct_change(fill_method=None).sub(cash, axis=0)
    return industry_momentum_weights(over_cash[list(INDUSTRY_FUNDS)], over_cash["SPY"])[0].iloc[-1]


# Never edit a rule: add a new one under a new name. tests/test_forward.py fails when a rule's output changes.
RULES: dict[str, Rule] = {
    "80/20": Rule(_mix(SPY=0.8, TLT=0.2), "benchmark"),
    "60/40": Rule(_mix(SPY=0.6, TLT=0.4), "calmer alternative"),
    "combined": Rule(_combined, "rejected"),
    "always held": Rule(_always_held, "comparison for combined"),
    "80/20 + half combined": Rule(_core_plus_combined, "rejected"),
    "industry momentum": Rule(_industry_momentum, "rejected", bps=10.0, short_fee=0.005),
}
ASSETS = tuple(sorted({"SPY", *TACTICAL, *INDUSTRY_FUNDS}))


def closes(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Closing time in UTC of US trading days (16:00 New York; early closes count as normal ones)."""
    return (days + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")


def decision_day(days: pd.DatetimeIndex, now: pd.Timestamp) -> pd.Timestamp:
    """Last trading day of the last month that is over in UTC, which is always after New York has closed."""
    this_month = now.tz_convert("UTC").tz_localize(None).to_period("M")
    done = days[days.to_period("M") == this_month - 1]
    if not len(done):
        raise ValueError(f"no prices for {this_month - 1}")
    if (done[-1] + pd.offsets.MonthEnd(0) - done[-1]).days > 4:
        raise ValueError(f"prices for {this_month - 1} stop at {done[-1].date()}")
    return done[-1]


def decide(prices: pd.DataFrame, cash: pd.Series, *, now: pd.Timestamp, code: str) -> pd.DataFrame:
    """Ledger rows of every rule for the last finished month, from prices up to its last day. ``CASH`` completes each book to one."""
    day = decision_day(prices.index, now)
    known, rate = prices.loc[:day], cash.loc[:day]
    gaps = known[list(ASSETS)].iloc[-1].isna()
    if gaps.any():
        raise ValueError(f"no price on {day.date()} for {list(gaps[gaps].index)}")
    rows = []
    for name, rule in RULES.items():
        w = rule.decide(known, rate).astype(float)
        if not np.isfinite(w).all():
            raise ValueError(f"{name} has no usable weights on {day.date()}")
        w = w[w != 0].round(6)
        w["CASH"] = round(1 - w.sum(), 6)
        rows += [(day.date().isoformat(), now.floor("s").isoformat(), code, name, asset, x) for asset, x in w.sort_index().items()]
    return pd.DataFrame(rows, columns=COLUMNS)


def read_ledger(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)


def append(path: Path, rows: pd.DataFrame) -> int:
    """Add the decisions that are not in the ledger yet and return how many. Existing lines are never touched."""
    old = read_ledger(path)
    have = set(zip(old["asof"], old["rule"], strict=True))
    new = rows[[key not in have for key in zip(rows["asof"], rows["rule"], strict=True)]]
    if len(new):
        path.parent.mkdir(parents=True, exist_ok=True)
        new.to_csv(path, mode="a", header=not path.exists(), index=False, lineterminator="\n")
    return len(new.drop_duplicates(["asof", "rule"]))


def live_weights(ledger: pd.DataFrame, rule: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The rule's weights on the day of the first close after each was recorded; decisions still waiting for one are left out."""
    mine = ledger[(ledger["rule"] == rule) & (ledger["asset"] != "CASH")]
    wide = mine.pivot(index=["asof", "recorded_at"], columns="asset", values="weight").fillna(0.0)
    place = closes(days).searchsorted(pd.DatetimeIndex(pd.to_datetime(wide.index.get_level_values("recorded_at"), utc=True)), side="right")
    traded = place < len(days)
    wide = wide[traded].set_axis(days[place[traded]])
    return wide[~wide.index.duplicated(keep="last")]


def forward_returns(ledger: pd.DataFrame, prices: pd.DataFrame, cash: pd.Series) -> dict[str, pd.Series]:
    """Daily returns over cash after costs of every rule in the ledger, from the day after its first trade."""
    out = {}
    for name in dict.fromkeys(ledger["rule"]):
        w = live_weights(ledger, name, prices.index)
        if len(w):
            px = prices[list(w.columns)].loc[w.index[0]:]
            out[name] = excess_returns(w, px, cash.loc[w.index[0]:], bps=RULES[name].bps, short_fee=RULES[name].short_fee).iloc[1:]
        else:
            out[name] = pd.Series(dtype=float)
    return out


def summary(returns: dict[str, pd.Series]) -> pd.DataFrame:
    """Per rule: trading days, total return over cash, volatility, Sharpe ratio and drawdown. Ratios need a year of data."""
    rows = {}
    for name, x in returns.items():
        long = len(x) >= 252
        rows[name] = {"days": len(x), "return": (1 + x).prod() - 1 if len(x) else np.nan, "volatility": x.std() * np.sqrt(252) if long else np.nan,
                      "sharpe": float(sharpe(x)) if long else np.nan, "drawdown": float(drawdown(x).min()) if len(x) else np.nan}
    return pd.DataFrame(rows).T
