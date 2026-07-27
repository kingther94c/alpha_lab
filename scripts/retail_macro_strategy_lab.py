"""Retail-friendly macro strategy demos and a self-contained HTML report.

The study deliberately favors public data, liquid ETFs, slow turnover, no leverage,
and no shorting. Macro observations are delayed before they can affect a signal,
portfolio decisions trade at the next close, idle cash earns the lagged 3-month
T-bill rate, and one-way implementation cost is charged on actual traded notional.

Generated artifacts live under ``data/results`` and ``reports``. The study is an
idea-screening demo, not a sealed holdout or a recommendation to trade.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from html import escape
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import yfinance as yf  # noqa: E402

from alpha_lab.analytics.returns import drawdown  # noqa: E402
from alpha_lab.backtest.metrics import summary  # noqa: E402
from alpha_lab.backtest.vector import DriftBacktestResult, run_drift_backtest  # noqa: E402
from alpha_lab.data.loaders.fred import (  # noqa: E402
    discount_rate_to_daily_rate,
    load_series,
)
from alpha_lab.data.loaders.yfinance import load_prices  # noqa: E402

START = "2006-01-01"
END = None
PERIODS = 252
BASE_COST_BPS = 4.0
OUT = ROOT / "data" / "results" / "retail_macro_strategy_lab"
REPORT = ROOT / "reports" / "retail_macro_strategy_lab.html"
YF_CACHE = OUT / "yfinance_cache"

TICKERS = [
    "CPER",
    "DBC",
    "EEM",
    "EFA",
    "GLD",
    "HYG",
    "IEF",
    "QQQ",
    "SPY",
    "TLT",
]
FRED_CODES = [
    "DFII10",
    "DTB3",
    "DTWEXBGS",
    "NFCI",
    "RRPONTSYD",
    "T10Y2Y",
    "T10YIE",
    "WALCL",
    "WTREGEN",
]

COLORS = {
    "credit": "#2563eb",
    "gold": "#d97706",
    "inflation": "#e11d48",
    "growth": "#16a34a",
    "liquidity": "#7c3aed",
    "fomc": "#0891b2",
    "breadth": "#475569",
    "ensemble": "#111827",
}


@dataclass
class Demo:
    """One strategy demo and the fields needed by the report."""

    slug: str
    name: str
    return_source: str
    returns: pd.Series
    benchmark_returns: pd.Series
    benchmark_name: str
    cash_returns: pd.Series
    allocation: str
    signal_as_of: pd.Timestamp
    trades: int
    mechanism: str
    signal_rule: str
    skeptic: str
    maturity: str
    scores: tuple[int, int, int, int]
    data_note: str


class FedCalendarParser(HTMLParser):
    """Extract headings and current-calendar rows without a third-party parser."""

    def __init__(self) -> None:
        super().__init__()
        self.headings: list[str] = []
        self.rows: list[tuple[int | None, str]] = []
        self._heading_tag: str | None = None
        self._heading_text: list[str] = []
        self._current_year: int | None = None
        self._row_depth = 0
        self._row_text: list[str] = []
        self._row_year: int | None = None

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        """Start collecting h4/h5 text and ``fomc-meeting`` div blocks."""
        if tag in {"h4", "h5"}:
            self._heading_tag = tag
            self._heading_text = []
        if tag != "div":
            return
        if self._row_depth:
            self._row_depth += 1
            return
        classes = dict(attrs).get("class") or ""
        if "fomc-meeting" in classes.split():
            self._row_depth = 1
            self._row_text = []
            self._row_year = self._current_year

    def handle_data(self, data: str) -> None:
        """Collect visible text for the active heading and row."""
        text = data.strip()
        if not text:
            return
        if self._heading_tag is not None:
            self._heading_text.append(text)
        if self._row_depth:
            self._row_text.append(text)

    def handle_endtag(self, tag: str) -> None:
        """Finish headings and row blocks."""
        if self._heading_tag == tag:
            text = " ".join(self._heading_text)
            self.headings.append(text)
            year_match = re.search(r"(20\d{2})\s+FOMC Meetings", text)
            if year_match is not None:
                self._current_year = int(year_match.group(1))
            self._heading_tag = None
            self._heading_text = []
        if tag == "div" and self._row_depth:
            self._row_depth -= 1
            if self._row_depth == 0:
                self.rows.append((self._row_year, " ".join(self._row_text)))
                self._row_text = []
                self._row_year = None


def download_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download adjusted ETF prices and the public FRED series."""
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    YF_CACHE.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(YF_CACHE))

    prices = load_prices(TICKERS, start=START, end=END, threads=False)
    missing = sorted(set(TICKERS) - set(prices.columns))
    if prices.empty or missing:
        raise RuntimeError(f"Market download is incomplete; missing={missing}")

    fred = load_series(FRED_CODES, start=START, end=END)
    missing_fred = sorted(set(FRED_CODES) - set(fred.columns))
    if fred.empty or missing_fred:
        raise RuntimeError(f"FRED download is incomplete; missing={missing_fred}")
    return prices.sort_index(), fred.sort_index()


def cash_returns_on_index(discount_rate: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Accrue a lagged 3-month T-bill return over actual calendar-day gaps."""
    daily_rate = discount_rate_to_daily_rate(discount_rate).reindex(index).ffill().shift(1)
    day_gap = index.to_series().diff().dt.days.fillna(0.0)
    returns = (1.0 + daily_rate) ** day_gap - 1.0
    return returns.fillna(0.0).rename("cash")


def month_end_dates(series: pd.Series) -> pd.DatetimeIndex:
    """Return completed business month-ends, excluding a partial final month."""
    valid = series.dropna()
    dates = valid.groupby(valid.index.to_period("M")).tail(1).index
    if len(dates):
        expected_end = pd.offsets.BMonthEnd().rollforward(dates[-1].normalize())
        if dates[-1].normalize() < expected_end:
            dates = dates[:-1]
    return dates


def bool_signal(raw: pd.Series) -> pd.Series:
    """Turn a signed score into a nullable Boolean signal."""
    return (raw > 0.0).where(raw.notna())


def run_rotation(
    prices: pd.DataFrame,
    cash: pd.Series,
    condition: pd.Series,
    on_weights: dict[str, float],
    off_weights: dict[str, float],
    *,
    cost_bps: float,
) -> tuple[DriftBacktestResult, str, pd.Timestamp]:
    """Run a monthly next-close, drift-aware long-only rotation."""
    assets = sorted(set(on_weights) | set(off_weights))
    valid_prices = prices[assets].dropna()
    decisions = month_end_dates(condition).intersection(valid_prices.index)
    if decisions.empty:
        raise RuntimeError(f"No valid decisions for assets={assets}")

    rows: list[dict[str, float]] = []
    for date in decisions:
        active = on_weights if bool(condition.loc[date]) else off_weights
        row = {asset: float(active.get(asset, 0.0)) for asset in assets}
        row["CASH"] = 1.0 - sum(row.values())
        rows.append(row)
    targets = pd.DataFrame(rows, index=decisions)

    strategy_prices = valid_prices.loc[decisions.min() :]
    targets = targets.loc[targets.index.intersection(strategy_prices.index)]
    result = run_drift_backtest(
        targets,
        strategy_prices,
        trading_bps=cost_bps,
        execution_delay_bars=1,
        cash_returns=cash.reindex(strategy_prices.index).fillna(0.0),
    )
    final_condition = bool(condition.loc[decisions[-1]])
    final_weights = on_weights if final_condition else off_weights
    allocation = " + ".join(f"{weight:.0%} {asset}" for asset, weight in final_weights.items())
    if not allocation:
        allocation = "100% CASH"
    return result, allocation, decisions[-1]


def buy_and_hold_returns(prices: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Return a buy-and-hold stream on the strategy's exact date index."""
    return prices.reindex(index).ffill().pct_change().fillna(0.0)


def _month_number(name: str) -> int:
    aliases = {
        "Jan": 1,
        "January": 1,
        "Feb": 2,
        "February": 2,
        "Mar": 3,
        "March": 3,
        "Apr": 4,
        "April": 4,
        "May": 5,
        "Jun": 6,
        "June": 6,
        "Jul": 7,
        "July": 7,
        "Aug": 8,
        "August": 8,
        "Sep": 9,
        "Sept": 9,
        "September": 9,
        "Oct": 10,
        "October": 10,
        "Nov": 11,
        "November": 11,
        "Dec": 12,
        "December": 12,
    }
    return aliases[name]


def _parse_historical_heading(text: str, year: int) -> pd.Timestamp | None:
    """Extract a scheduled meeting's decision date from a Fed historical heading."""
    lowered = text.lower()
    if "meeting" not in lowered or any(
        flag in lowered for flag in ("unscheduled", "cancelled", "notation vote")
    ):
        return None
    left = text.split(" Meeting")[0].strip()
    try:
        month_part, day_part = left.rsplit(" ", 1)
        end_month = month_part.split("/")[-1]
        end_day = int(day_part.replace("*", "").split("-")[-1])
        return pd.Timestamp(year, _month_number(end_month), end_day)
    except (KeyError, TypeError, ValueError):
        return None


def scrape_fomc_calendar() -> pd.DatetimeIndex:
    """Scrape scheduled FOMC decision dates from official Federal Reserve pages."""
    headers = {"User-Agent": "alpha-lab-retail-macro-research/1.0"}
    dates: list[pd.Timestamp] = []
    for year in range(2006, 2021):
        url = f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        parser = FedCalendarParser()
        parser.feed(response.text)
        for heading in parser.headings:
            parsed = _parse_historical_heading(heading, year)
            if parsed is not None:
                dates.append(parsed)

    current_url = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
    response = requests.get(current_url, headers=headers, timeout=30)
    response.raise_for_status()
    parser = FedCalendarParser()
    parser.feed(response.text)
    for year, text in parser.rows:
        if any(flag in text.lower() for flag in ("notation vote", "cancelled", "unscheduled")):
            continue
        match = re.match(
            r"([A-Za-z]+(?:/[A-Za-z]+)?)\s+(\d+(?:-\d+)?\*?)",
            text,
        )
        if year is None or match is None:
            continue
        month_text = match.group(1).split("/")[-1]
        day_text = match.group(2).replace("*", "").split("-")[-1]
        try:
            dates.append(pd.Timestamp(year, _month_number(month_text), int(day_text)))
        except (KeyError, ValueError):
            continue
    return pd.DatetimeIndex(sorted(set(dates)))


def run_fomc_drift(
    prices: pd.DataFrame,
    cash: pd.Series,
    scheduled_dates: pd.DatetimeIndex,
    *,
    cost_bps: float,
) -> tuple[pd.Series, str, pd.Timestamp, int]:
    """Buy SPY at the prior close and sell at the scheduled decision-day close."""
    event_dates = scheduled_dates.intersection(prices.index)
    event_dates = event_dates[event_dates >= pd.Timestamp(START)]
    if event_dates.empty:
        raise RuntimeError("No FOMC dates intersect the SPY price history")
    index = prices.loc[event_dates.min() :].index
    returns = cash.reindex(index).fillna(0.0).rename("FOMC drift")
    spy_returns = prices["SPY"].pct_change().reindex(index).fillna(0.0)
    mask = index.isin(event_dates)
    returns.loc[mask] = spy_returns.loc[mask] - 2.0 * cost_bps / 10_000.0
    next_dates = scheduled_dates[scheduled_dates > index.max()]
    allocation = (
        f"100% CASH；下一次计划窗口 {next_dates[0].date()}"
        if len(next_dates)
        else "100% CASH；当前官网日历内无未来会议"
    )
    return returns, allocation, event_dates[-1], len(event_dates)


def build_demos(
    prices: pd.DataFrame,
    fred: pd.DataFrame,
    scheduled_dates: pd.DatetimeIndex,
    *,
    cost_bps: float,
) -> tuple[list[Demo], pd.Series]:
    """Build the seven fixed-rule strategy demos."""
    index = prices.index
    cash = cash_returns_on_index(fred["DTB3"], index)

    # Daily market-implied observations are allowed into a signal one session later.
    available = fred.reindex(index).ffill().shift(1)

    # H.4.1 Wednesday levels are released Thursday; first use is Friday close.
    walcl = fred["WALCL"].reindex(index).ffill().shift(2)
    tga = fred["WTREGEN"].reindex(index).ffill().shift(2)
    rrp = fred["RRPONTSYD"].reindex(index).ffill().shift(1) * 1_000.0
    net_liquidity = walcl - tga - rrp

    demos: list[Demo] = []

    credit_ratio = prices["HYG"] / prices["IEF"]
    credit_score = credit_ratio - credit_ratio.rolling(200, min_periods=200).mean()
    credit_condition = bool_signal(credit_score)
    result, allocation, signal_date = run_rotation(
        prices,
        cash,
        credit_condition,
        {"SPY": 1.0},
        {"IEF": 1.0},
        cost_bps=cost_bps,
    )
    demos.append(
        Demo(
            slug="credit",
            name="信用金丝雀轮动",
            return_source="信用风险溢价 / 风险规避",
            returns=result.returns.rename("信用金丝雀"),
            benchmark_returns=buy_and_hold_returns(prices["SPY"], result.returns.index),
            benchmark_name="SPY 买入持有",
            cash_returns=cash.reindex(result.returns.index),
            allocation=allocation,
            signal_as_of=signal_date,
            trades=int(result.trade_flags.sum()),
            mechanism="高收益债相对国债走弱，往往反映融资条件收紧和风险承受力下降。",
            signal_rule="月末：HYG/IEF 高于其 200 日均线持有 SPY，否则持有 IEF。",
            skeptic="HYG 同时含利率久期与信用暴露；200 日均线本质仍是拥挤的趋势规则。",
            maturity="Ready / accept-candidate",
            scores=(3, 4, 5, 5),
            data_note="纯可交易价格，避免了免费 HY OAS 历史缩短到 3 年的问题。",
        )
    )

    gold_score = pd.concat(
        [
            -available["DFII10"].diff(63),
            -available["DTWEXBGS"].pct_change(63),
        ],
        axis=1,
    ).min(axis=1, skipna=False)
    gold_condition = bool_signal(gold_score)
    result, allocation, signal_date = run_rotation(
        prices,
        cash,
        gold_condition,
        {"GLD": 1.0},
        {},
        cost_bps=cost_bps,
    )
    demos.append(
        Demo(
            slug="gold",
            name="实际利率 × 美元黄金状态",
            return_source="货币制度 / 实际利率敏感性",
            returns=result.returns.rename("黄金状态"),
            benchmark_returns=buy_and_hold_returns(prices["GLD"], result.returns.index),
            benchmark_name="GLD 买入持有",
            cash_returns=cash.reindex(result.returns.index),
            allocation=allocation,
            signal_as_of=signal_date,
            trades=int(result.trade_flags.sum()),
            mechanism="黄金通常受益于实际利率下降和美元走弱，两者同时出现时宏观顺风更干净。",
            signal_rule="月末：10 年实际利率 63 日下降且广义美元 63 日走弱，持有 GLD；否则现金。",
            skeptic="关系会在避险冲击中失效；两个条件的交集可能错过大量黄金上涨阶段。",
            maturity="Developing / needs-revision",
            scores=(3, 4, 5, 4),
            data_note="DFII10 与 DTWEXBGS 均为日频 FRED；统一滞后一个交易日。",
        )
    )

    inflation_score = pd.concat(
        [
            available["T10YIE"].diff(63),
            -available["DTWEXBGS"].pct_change(63),
        ],
        axis=1,
    ).min(axis=1, skipna=False)
    inflation_condition = bool_signal(inflation_score)
    result, allocation, signal_date = run_rotation(
        prices,
        cash,
        inflation_condition,
        {"DBC": 1.0},
        {"IEF": 1.0},
        cost_bps=cost_bps,
    )
    demos.append(
        Demo(
            slug="inflation",
            name="再通胀商品轮动",
            return_source="通胀风险溢价 / 商品趋势",
            returns=result.returns.rename("再通胀轮动"),
            benchmark_returns=buy_and_hold_returns(prices["DBC"], result.returns.index),
            benchmark_name="DBC 买入持有",
            cash_returns=cash.reindex(result.returns.index),
            allocation=allocation,
            signal_as_of=signal_date,
            trades=int(result.trade_flags.sum()),
            mechanism="通胀预期上行且美元走弱时，名义商品价格同时得到需求与计价货币支持。",
            signal_rule="月末：10 年盈亏平衡通胀 63 日上升且美元走弱持有 DBC，否则 IEF。",
            skeptic="DBC 含期货展期成本；盈亏平衡通胀也包含流动性溢价，并非纯通胀预期。",
            maturity="Developing / needs-revision",
            scores=(3, 4, 5, 4),
            data_note="免费数据完整；但 ETF 回测混合了商品现货方向和期货曲线展期。",
        )
    )

    copper_gold = prices["CPER"] / prices["GLD"]
    growth_market_score = copper_gold - copper_gold.rolling(200, min_periods=200).mean()
    curve_score = available["T10Y2Y"].diff(63)
    growth_score = pd.concat([growth_market_score, curve_score], axis=1).min(
        axis=1, skipna=False
    )
    growth_condition = bool_signal(growth_score)
    result, allocation, signal_date = run_rotation(
        prices,
        cash,
        growth_condition,
        {"SPY": 1.0},
        {"TLT": 1.0},
        cost_bps=cost_bps,
    )
    demos.append(
        Demo(
            slug="growth",
            name="铜金比 × 曲线增长脉冲",
            return_source="跨资产领先关系 / 周期风险溢价",
            returns=result.returns.rename("增长脉冲"),
            benchmark_returns=buy_and_hold_returns(prices["SPY"], result.returns.index),
            benchmark_name="SPY 买入持有",
            cash_returns=cash.reindex(result.returns.index),
            allocation=allocation,
            signal_as_of=signal_date,
            trades=int(result.trade_flags.sum()),
            mechanism="铜相对黄金走强和收益率曲线阶段性变陡，分别代理实际增长与周期再加速。",
            signal_rule="月末：CPER/GLD 高于 200 日均线且 10Y-2Y 63 日变陡，SPY；否则 TLT。",
            skeptic="曲线变陡既可能是增长，也可能是通胀或衰退式牛陡；TLT 在通胀冲击中并不防守。",
            maturity="Developing / needs-revision",
            scores=(4, 4, 4, 4),
            data_note="CPER 从 2011 年才有可用历史，因此有效样本明显短于其他方向。",
        )
    )

    liquidity_change = net_liquidity.diff(63)
    liquidity_condition = bool_signal(liquidity_change)
    result, allocation, signal_date = run_rotation(
        prices,
        cash,
        liquidity_condition,
        {"QQQ": 1.0},
        {"IEF": 1.0},
        cost_bps=cost_bps,
    )
    demos.append(
        Demo(
            slug="liquidity",
            name="Fed 净流动性脉冲",
            return_source="资产负债表流量 / 风险承受力",
            returns=result.returns.rename("净流动性"),
            benchmark_returns=buy_and_hold_returns(prices["QQQ"], result.returns.index),
            benchmark_name="QQQ 买入持有",
            cash_returns=cash.reindex(result.returns.index),
            allocation=allocation,
            signal_as_of=signal_date,
            trades=int(result.trade_flags.sum()),
            mechanism="Fed 资产扩张、TGA 回落或逆回购余额下降，可能释放可用于风险资产的边际流动性。",
            signal_rule="月末：WALCL − TGA − RRP 的 63 日变化为正持有 QQQ，否则 IEF。",
            skeptic="“净流动性”是会计代理而非因果恒等式；周度发布时间、修订和单位换算都可能造假象。",
            maturity="Raw / park pending ALFRED",
            scores=(4, 3, 4, 3),
            data_note="H.4.1 周三观察值延迟到周五使用；正式研究必须用 ALFRED vintages 重跑。",
        )
    )

    fomc_returns, allocation, signal_date, trade_count = run_fomc_drift(
        prices,
        cash,
        scheduled_dates,
        cost_bps=cost_bps,
    )
    demos.append(
        Demo(
            slug="fomc",
            name="FOMC 预公告漂移",
            return_source="日历效应 / 事件风险补偿",
            returns=fomc_returns,
            benchmark_returns=buy_and_hold_returns(prices["SPY"], fomc_returns.index),
            benchmark_name="SPY 买入持有",
            cash_returns=cash.reindex(fomc_returns.index),
            allocation=allocation,
            signal_as_of=signal_date,
            trades=trade_count * 2,
            mechanism="在已知政策公告前持有隔夜风险，可能获得不确定性消退与预先风险补偿。",
            signal_rule="仅在例行 FOMC 决议日持有 SPY：前一收盘买入，公告日收盘卖出；其余现金。",
            skeptic="每年只有约 8 次，统计功效低；效应可能已因公开文献和盘前/盘中交易而衰减。",
            maturity="Ready / accept-candidate",
            scores=(3, 4, 5, 5),
            data_note="会议日来自 Fed 官网，排除 unscheduled、cancelled 与 notation vote。",
        )
    )

    risk_assets = ["SPY", "EFA", "EEM", "DBC", "HYG"]
    moving_averages = prices[risk_assets].rolling(200, min_periods=200).mean()
    above = prices[risk_assets].gt(moving_averages)
    ready = moving_averages.notna().all(axis=1)
    breadth_score = (above.sum(axis=1) - 2.5).where(ready)
    breadth_condition = bool_signal(breadth_score)
    result, allocation, signal_date = run_rotation(
        prices,
        cash,
        breadth_condition,
        {asset: 0.2 for asset in risk_assets},
        {"TLT": 1.0},
        cost_bps=cost_bps,
    )
    demos.append(
        Demo(
            slug="breadth",
            name="跨资产趋势广度",
            return_source="趋势 / 延迟反应",
            returns=result.returns.rename("趋势广度"),
            benchmark_returns=buy_and_hold_returns(prices["SPY"], result.returns.index),
            benchmark_name="SPY 买入持有",
            cash_returns=cash.reindex(result.returns.index),
            allocation=allocation,
            signal_as_of=signal_date,
            trades=int(result.trade_flags.sum()),
            mechanism="多个风险袖套同步站上长期趋势时，宏观扩张更可能是广泛而非单一市场幻觉。",
            signal_rule="月末：5 个风险 ETF 中至少 3 个站上 200 日均线则等权持有，否则 TLT。",
            skeptic="这是高可交易、低新颖度的趋势基线；2008 后债股负相关不保证未来成立。",
            maturity="Ready / robustness baseline",
            scores=(2, 4, 5, 5),
            data_note="只用 ETF 调整收盘价；最容易复现，也是检验复杂宏观模型的便宜基线。",
        )
    )
    return demos, cash


def stats_row(
    returns: pd.Series,
    cash_returns: pd.Series,
    *,
    trades: int | None = None,
) -> dict[str, float]:
    """Compute total-return and cash-hurdle statistics."""
    aligned = pd.concat(
        [returns.rename("strategy"), cash_returns.rename("cash")], axis=1
    ).dropna()
    if len(aligned) < 2:
        return {}
    total = summary(aligned["strategy"], periods=PERIODS)
    cash_stats = summary(aligned["cash"], periods=PERIODS)
    excess = aligned["strategy"] - aligned["cash"]
    excess_std = float(excess.std(ddof=1))
    years = len(aligned) / PERIODS
    return {
        "Start": aligned.index.min().date().isoformat(),
        "End": aligned.index.max().date().isoformat(),
        "Years": years,
        "CAGR": total["CAGR"],
        "CashCAGR": cash_stats["CAGR"],
        "ExcessCAGR": total["CAGR"] - cash_stats["CAGR"],
        "AnnVol": total["AnnVol"],
        "ExcessSharpe": (
            float(excess.mean() / excess_std * np.sqrt(PERIODS))
            if excess_std > 0
            else np.nan
        ),
        "MaxDD": total["MaxDD"],
        "Calmar": total["Calmar"],
        "TradesPerYear": float(trades / years) if trades is not None and years > 0 else np.nan,
    }


def metrics_table(demos: list[Demo]) -> pd.DataFrame:
    """Build one strategy-vs-benchmark metrics table."""
    rows: list[dict[str, object]] = []
    for demo in demos:
        strategy = stats_row(demo.returns, demo.cash_returns, trades=demo.trades)
        benchmark = stats_row(demo.benchmark_returns, demo.cash_returns)
        rows.append(
            {
                "Strategy": demo.name,
                **strategy,
                "Benchmark": demo.benchmark_name,
                "BenchmarkCAGR": benchmark["CAGR"],
                "BenchmarkExcessSharpe": benchmark["ExcessSharpe"],
                "BenchmarkMaxDD": benchmark["MaxDD"],
            }
        )
    return pd.DataFrame(rows).set_index("Strategy")


def ensemble_returns(demos: list[Demo], start: str = "2012-01-01") -> pd.Series:
    """Equal-weight all available demo sleeves, with no cross-sleeve rebalance cost."""
    frame = pd.concat(
        {demo.name: demo.returns for demo in demos},
        axis=1,
        sort=False,
    ).sort_index().loc[start:]
    frame = frame.dropna()
    return frame.mean(axis=1).rename("7方向等权篮子")


def subperiod_table(demos: list[Demo]) -> pd.DataFrame:
    """Measure broad regime stability without labeling it a sealed holdout."""
    periods = {
        "早期（至 2017）": (None, "2017-12-31"),
        "近期（2018+）": ("2018-01-01", None),
    }
    rows: list[dict[str, object]] = []
    for demo in demos:
        for label, (start, end) in periods.items():
            strategy = demo.returns.loc[start:end]
            cash = demo.cash_returns.reindex(strategy.index)
            row = stats_row(strategy, cash)
            if row and row["Years"] >= 2.0:
                rows.append(
                    {
                        "Strategy": demo.name,
                        "Period": label,
                        "Years": row["Years"],
                        "CAGR": row["CAGR"],
                        "ExcessSharpe": row["ExcessSharpe"],
                        "MaxDD": row["MaxDD"],
                    }
                )
    return pd.DataFrame(rows)


def cost_sensitivity_table(
    builder: Callable[[float], list[Demo]],
    costs: tuple[float, ...] = (0.0, 4.0, 8.0),
) -> pd.DataFrame:
    """Re-run all fixed rules at three one-way implementation-cost levels."""
    rows: list[dict[str, object]] = []
    for cost in costs:
        for demo in builder(cost):
            stats = stats_row(demo.returns, demo.cash_returns)
            rows.append(
                {
                    "Strategy": demo.name,
                    "OneWayCostBps": cost,
                    "CAGR": stats["CAGR"],
                    "ExcessSharpe": stats["ExcessSharpe"],
                    "MaxDD": stats["MaxDD"],
                }
            )
    return pd.DataFrame(rows)


def monthly_correlation(demos: list[Demo]) -> pd.DataFrame:
    """Pairwise correlation of compounded monthly demo returns."""
    daily = pd.concat(
        {demo.name: demo.returns for demo in demos},
        axis=1,
        sort=False,
    ).sort_index().loc["2012-01-01":]
    monthly = (1.0 + daily).resample("ME").prod() - 1.0
    return monthly.corr()


def current_signal_table(demos: list[Demo]) -> pd.DataFrame:
    """Current target and latest decision timestamp for every demo."""
    return pd.DataFrame(
        [
            {
                "Strategy": demo.name,
                "SignalAsOf": demo.signal_as_of.date().isoformat(),
                "Target": demo.allocation,
                "Maturity": demo.maturity,
            }
            for demo in demos
        ]
    )


def data_inventory(prices: pd.DataFrame, fred: pd.DataFrame) -> pd.DataFrame:
    """Map each direction to a retail implementation and point-in-time risk."""
    rows = [
        {
            "Direction": "信用金丝雀",
            "Inputs": "HYG / IEF 调整价格",
            "Frequency": "日频",
            "History": f"{prices['HYG'].first_valid_index().date()} → {prices['HYG'].last_valid_index().date()}",
            "PIT risk": "低",
            "Retail vehicle": "SPY ↔ IEF",
            "Status": "已 demo",
        },
        {
            "Direction": "实际利率 × 美元黄金",
            "Inputs": "DFII10, DTWEXBGS",
            "Frequency": "日频",
            "History": f"{fred['DFII10'].first_valid_index().date()} → {fred['DFII10'].last_valid_index().date()}",
            "PIT risk": "低-中；滞后 1 日",
            "Retail vehicle": "GLD ↔ 现金",
            "Status": "已 demo",
        },
        {
            "Direction": "再通胀商品",
            "Inputs": "T10YIE, DTWEXBGS",
            "Frequency": "日频",
            "History": f"{fred['T10YIE'].first_valid_index().date()} → {fred['T10YIE'].last_valid_index().date()}",
            "PIT risk": "低-中；滞后 1 日",
            "Retail vehicle": "DBC ↔ IEF",
            "Status": "已 demo",
        },
        {
            "Direction": "铜金比 × 曲线增长",
            "Inputs": "CPER / GLD, T10Y2Y",
            "Frequency": "日频",
            "History": f"{prices['CPER'].first_valid_index().date()} → {prices['CPER'].last_valid_index().date()}",
            "PIT risk": "低；样本短",
            "Retail vehicle": "SPY ↔ TLT",
            "Status": "已 demo",
        },
        {
            "Direction": "Fed 净流动性",
            "Inputs": "WALCL − WTREGEN − RRPONTSYD",
            "Frequency": "周/日混频",
            "History": f"{fred['WALCL'].first_valid_index().date()} → {fred['WALCL'].last_valid_index().date()}",
            "PIT risk": "高；需 vintages",
            "Retail vehicle": "QQQ ↔ IEF",
            "Status": "已 demo / 仅研究",
        },
        {
            "Direction": "FOMC 预公告漂移",
            "Inputs": "Fed 例会日历",
            "Frequency": "约 8 次/年",
            "History": "2006 → 当前",
            "PIT risk": "低；日历预先公布",
            "Retail vehicle": "SPY ↔ 现金",
            "Status": "已 demo",
        },
        {
            "Direction": "跨资产趋势广度",
            "Inputs": "SPY/EFA/EEM/DBC/HYG",
            "Frequency": "日频，月末决策",
            "History": f"{prices['HYG'].first_valid_index().date()} → {prices['SPY'].last_valid_index().date()}",
            "PIT risk": "低",
            "Retail vehicle": "5 ETF 篮子 ↔ TLT",
            "Status": "已 demo",
        },
        {
            "Direction": "带融资压力闸门的 FX carry",
            "Inputs": "各国短端利率 + FX spot",
            "Frequency": "日/月频",
            "History": "FRED/OECD 可拼接",
            "PIT risk": "中-高；跨国发布日期",
            "Retail vehicle": "货币 ETF / CME 微型期货",
            "Status": "下一阶段",
        },
        {
            "Direction": "Treasury 拍卖供给冲击",
            "Inputs": "Treasury auction / Fiscal Data",
            "Frequency": "事件",
            "History": "官网结构化数据",
            "PIT risk": "低；事件时间已知",
            "Retail vehicle": "IEF / TLT",
            "Status": "下一阶段",
        },
        {
            "Direction": "预测市场宏观概率闸门",
            "Inputs": "Polymarket 概率与流动性",
            "Frequency": "事件/分钟",
            "History": "公开 API，历史映射不稳定",
            "PIT risk": "中；市场存活偏差",
            "Retail vehicle": "仅作 ETF 仓位闸门",
            "Status": "下一阶段",
        },
        {
            "Direction": "波动率风险溢价",
            "Inputs": "期权 IV / skew / 完整链",
            "Frequency": "日频",
            "History": "免费可靠历史缺口",
            "PIT risk": "中；报价/存活偏差",
            "Retail vehicle": "定义风险价差",
            "Status": "数据不足，暂缓",
        },
    ]
    return pd.DataFrame(rows)


def fig_b64(fig: plt.Figure) -> str:
    """Encode one Matplotlib figure for embedding in a self-contained report."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build_charts(
    demos: list[Demo],
    ensemble: pd.Series,
    correlations: pd.DataFrame,
    metrics: pd.DataFrame,
    scheduled_dates: pd.DatetimeIndex,
    prices: pd.DataFrame,
) -> dict[str, str]:
    """Render the report's compact chart set."""
    charts: dict[str, str] = {}
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
        }
    )

    start = "2012-01-01"
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for demo in demos:
        returns = demo.returns.loc[start:]
        if returns.empty:
            continue
        wealth = (1.0 + returns).cumprod()
        wealth /= wealth.iloc[0]
        ax.plot(wealth.index, wealth, lw=1.05, alpha=0.78, color=COLORS[demo.slug], label=demo.name)
    ensemble_wealth = (1.0 + ensemble).cumprod()
    ensemble_wealth /= ensemble_wealth.iloc[0]
    ax.plot(
        ensemble_wealth.index,
        ensemble_wealth,
        lw=2.5,
        color=COLORS["ensemble"],
        label="7方向等权篮子",
    )
    ax.set_title("固定规则 demo：2012 年以来财富曲线（各自归一到 1）")
    ax.set_ylabel("Wealth")
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, loc="upper left")
    charts["wealth"] = fig_b64(fig)

    fig, ax = plt.subplots(figsize=(10, 4.7))
    for demo in demos:
        dd = drawdown(demo.returns.loc[start:])
        ax.plot(dd.index, dd, lw=1.0, alpha=0.75, color=COLORS[demo.slug], label=demo.name)
    ensemble_dd = drawdown(ensemble)
    ax.plot(
        ensemble_dd.index,
        ensemble_dd,
        lw=2.4,
        color=COLORS["ensemble"],
        label="7方向等权篮子",
    )
    ax.set_title("回撤路径：独立收益来源的价值主要体现在组合层")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(lambda value, _pos: f"{value:.0%}")
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, loc="lower left")
    charts["drawdown"] = fig_b64(fig)

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    image = ax.imshow(correlations.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    labels = correlations.columns.tolist()
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = correlations.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.55 else "#111827",
                fontsize=8,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("2012+ 月度收益相关性")
    charts["correlation"] = fig_b64(fig)

    fig, ax = plt.subplots(figsize=(8.4, 5.3))
    for demo in demos:
        row = metrics.loc[demo.name]
        ax.scatter(
            row["AnnVol"],
            row["CAGR"],
            s=80 + abs(row["MaxDD"]) * 420,
            color=COLORS[demo.slug],
            alpha=0.82,
            edgecolor="white",
            linewidth=0.8,
        )
        ax.annotate(
            demo.name,
            (row["AnnVol"], row["CAGR"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("风险—收益地图（气泡越大，最大回撤越深）")
    ax.set_xlabel("年化波动")
    ax.set_ylabel("CAGR")
    ax.xaxis.set_major_formatter(lambda value, _pos: f"{value:.0%}")
    ax.yaxis.set_major_formatter(lambda value, _pos: f"{value:.0%}")
    ax.grid(alpha=0.2)
    charts["scatter"] = fig_b64(fig)

    past_events = scheduled_dates.intersection(prices.index)
    event_returns = prices["SPY"].pct_change().reindex(past_events).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].hist(event_returns * 100.0, bins=22, color=COLORS["fomc"], alpha=0.82)
    axes[0].axvline(event_returns.mean() * 100.0, color="#111827", ls="--", lw=1.3)
    axes[0].set_title("FOMC 决议日 SPY 收益分布")
    axes[0].set_xlabel("%")
    event_wealth = (1.0 + event_returns - 2.0 * BASE_COST_BPS / 10_000.0).cumprod()
    axes[1].plot(event_wealth.index, event_wealth, color=COLORS["fomc"], lw=2.0)
    axes[1].set_title("只串联决议日（已扣往返成本）")
    axes[1].set_ylabel("Event-only wealth")
    for axis in axes:
        axis.grid(alpha=0.2)
    charts["fomc"] = fig_b64(fig)
    return charts


def fmt_pct(value: object, digits: int = 1) -> str:
    """Format a decimal value as a percentage."""
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}%}"


def fmt_num(value: object, digits: int = 2) -> str:
    """Format a number while tolerating missing values."""
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def html_table(
    frame: pd.DataFrame,
    *,
    percent_columns: set[str] | None = None,
    number_columns: set[str] | None = None,
    index: bool = False,
) -> str:
    """Render a compact, escaped HTML table."""
    percent_columns = percent_columns or set()
    number_columns = number_columns or set()
    display = frame.copy()
    for column in display.columns:
        if column in percent_columns:
            display[column] = display[column].map(fmt_pct)
        elif column in number_columns:
            display[column] = display[column].map(fmt_num)
        else:
            display[column] = display[column].map(lambda value: escape(str(value)))
    return display.to_html(index=index, escape=False, border=0, classes="data-table")


def idea_cards_html(demos: list[Demo]) -> str:
    """Render the seven scored idea cards."""
    cards: list[str] = []
    for rank, demo in enumerate(demos, 1):
        novelty, mechanism, testability, tradability = demo.scores
        cards.append(
            f"""
            <article class="idea-card">
              <div class="idea-rank">#{rank}</div>
              <div>
                <h3>{escape(demo.name)}</h3>
                <p class="kicker">{escape(demo.return_source)} · {escape(demo.maturity)}</p>
                <p><strong>机制：</strong>{escape(demo.mechanism)}</p>
                <p><strong>固定规则：</strong>{escape(demo.signal_rule)}</p>
                <p><strong>反方：</strong>{escape(demo.skeptic)}</p>
                <p><strong>数据：</strong>{escape(demo.data_note)}</p>
                <div class="scores">
                  <span>新颖 {novelty}/5</span><span>机制 {mechanism}/5</span>
                  <span>可测 {testability}/5</span><span>可交易 {tradability}/5</span>
                </div>
              </div>
            </article>
            """
        )
    return "\n".join(cards)


def render_report(
    demos: list[Demo],
    metrics: pd.DataFrame,
    ensemble_stats: dict[str, float],
    inventory: pd.DataFrame,
    correlations: pd.DataFrame,
    subperiods: pd.DataFrame,
    cost_sensitivity: pd.DataFrame,
    current_signals: pd.DataFrame,
    charts: dict[str, str],
    *,
    data_end: pd.Timestamp,
    fomc_events: int,
) -> str:
    """Build the self-contained Chinese HTML report."""
    metrics_display = metrics.reset_index()[
        [
            "Strategy",
            "Start",
            "CAGR",
            "CashCAGR",
            "ExcessSharpe",
            "AnnVol",
            "MaxDD",
            "TradesPerYear",
            "Benchmark",
            "BenchmarkCAGR",
            "BenchmarkExcessSharpe",
            "BenchmarkMaxDD",
        ]
    ].rename(
        columns={
            "Strategy": "策略",
            "Start": "起始",
            "CAGR": "CAGR",
            "CashCAGR": "现金CAGR",
            "ExcessSharpe": "超现金Sharpe",
            "AnnVol": "年化波动",
            "MaxDD": "最大回撤",
            "TradesPerYear": "年均交易腿",
            "Benchmark": "基准",
            "BenchmarkCAGR": "基准CAGR",
            "BenchmarkExcessSharpe": "基准超现金Sharpe",
            "BenchmarkMaxDD": "基准最大回撤",
        }
    )
    subperiod_display = subperiods.rename(
        columns={
            "Strategy": "策略",
            "Period": "区间",
            "Years": "年数",
            "CAGR": "CAGR",
            "ExcessSharpe": "超现金Sharpe",
            "MaxDD": "最大回撤",
        }
    )
    cost_pivot = cost_sensitivity.pivot(
        index="Strategy", columns="OneWayCostBps", values="CAGR"
    ).reset_index()
    cost_pivot.columns = ["策略", *[f"{value:g} bps" for value in cost_pivot.columns[1:]]]
    corr_values = correlations.where(
        ~np.eye(len(correlations), dtype=bool)
    ).stack()
    median_corr = float(corr_values.median())

    demo_mask = inventory["Status"].str.contains("已 demo")
    extension_rows = inventory.loc[~demo_mask].copy()
    demo_rows = inventory.loc[demo_mask].copy()
    best_by_sharpe = metrics["ExcessSharpe"].idxmax()
    lowest_corr = correlations.abs().where(
        ~np.eye(len(correlations), dtype=bool)
    ).stack().idxmin()

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retail Macro Strategy Lab</title>
<style>
:root {{
  --ink:#0f172a; --muted:#64748b; --line:#dbe3ee; --paper:#ffffff;
  --wash:#f4f7fb; --blue:#2563eb; --green:#047857; --amber:#b45309; --red:#be123c;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--wash); color:var(--ink); font-family:Inter,"Microsoft YaHei","PingFang SC",Arial,sans-serif; line-height:1.65; }}
a {{ color:var(--blue); text-decoration:none; }}
a:hover {{ text-decoration:underline; }}
.wrap {{ max-width:1180px; margin:auto; padding:0 26px 70px; }}
.hero {{ margin:22px 0; padding:46px; border-radius:24px; color:white; background:linear-gradient(135deg,#0f172a 0%,#173b69 57%,#0f766e 100%); box-shadow:0 20px 60px rgba(15,23,42,.18); }}
.eyebrow {{ text-transform:uppercase; letter-spacing:.14em; font-size:12px; opacity:.78; }}
h1 {{ font-size:44px; line-height:1.1; margin:10px 0 14px; max-width:820px; }}
.hero p {{ max-width:850px; color:#dbeafe; font-size:17px; }}
.hero-grid,.stat-grid,.two-col,.three-col {{ display:grid; gap:16px; }}
.hero-grid {{ grid-template-columns:repeat(4,1fr); margin-top:28px; }}
.hero-stat {{ border:1px solid rgba(255,255,255,.17); background:rgba(255,255,255,.08); padding:16px; border-radius:14px; }}
.hero-stat b {{ font-size:24px; display:block; }}
.hero-stat span {{ font-size:12px; color:#bfdbfe; }}
.section {{ background:var(--paper); border:1px solid var(--line); border-radius:20px; padding:30px; margin:18px 0; box-shadow:0 6px 24px rgba(15,23,42,.045); }}
.section h2 {{ margin:0 0 8px; font-size:28px; }}
.section-lead {{ color:var(--muted); margin:0 0 22px; max-width:920px; }}
.callout {{ border-left:5px solid var(--blue); background:#eff6ff; padding:16px 18px; border-radius:10px; margin:18px 0; }}
.callout.warn {{ border-color:var(--amber); background:#fffbeb; }}
.callout.danger {{ border-color:var(--red); background:#fff1f2; }}
.stat-grid {{ grid-template-columns:repeat(4,1fr); }}
.stat-card {{ border:1px solid var(--line); border-radius:14px; padding:16px; }}
.stat-card b {{ display:block; font-size:24px; }}
.stat-card span {{ color:var(--muted); font-size:12px; }}
.chart {{ width:100%; border:1px solid var(--line); border-radius:14px; margin:14px 0; background:white; }}
.two-col {{ grid-template-columns:1fr 1fr; }}
.three-col {{ grid-template-columns:repeat(3,1fr); }}
.scroll {{ overflow-x:auto; border:1px solid var(--line); border-radius:12px; }}
.data-table {{ width:100%; border-collapse:collapse; font-size:12px; background:white; }}
.data-table th {{ text-align:left; position:sticky; top:0; background:#eef3f9; color:#334155; }}
.data-table th,.data-table td {{ padding:9px 10px; border-bottom:1px solid #e8edf4; white-space:nowrap; }}
.data-table tr:hover td {{ background:#f8fafc; }}
.idea-card {{ display:grid; grid-template-columns:48px 1fr; gap:14px; border-top:1px solid var(--line); padding:20px 0; }}
.idea-card:first-child {{ border-top:0; }}
.idea-card h3 {{ margin:0; font-size:19px; }}
.idea-card p {{ margin:5px 0; font-size:13px; }}
.idea-rank {{ display:flex; align-items:center; justify-content:center; width:42px; height:42px; color:white; background:#0f766e; border-radius:12px; font-weight:700; }}
.kicker {{ color:var(--blue); }}
.scores {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:9px; }}
.scores span,.pill {{ padding:3px 8px; border-radius:999px; background:#eef2ff; color:#3730a3; font-size:11px; }}
.method li {{ margin:8px 0; }}
.footer {{ color:var(--muted); font-size:12px; text-align:center; margin-top:28px; }}
code {{ background:#f1f5f9; padding:2px 5px; border-radius:5px; }}
@media (max-width:850px) {{
  .hero {{ padding:28px; }} h1 {{ font-size:34px; }}
  .hero-grid,.stat-grid,.two-col,.three-col {{ grid-template-columns:1fr; }}
}}
</style>
</head>
<body>
<main class="wrap">
  <header class="hero">
    <div class="eyebrow">alpha_lab · idea → demo → leakage audit</div>
    <h1>散户可执行的 Macro Strategy Lab</h1>
    <p>从数据能不能拿、拿到时市场是否已经知道、散户能不能用低摩擦 ETF 实现出发，系统发散 11 个方向，并把其中 7 个做成固定规则 demo。这里寻找的是可复现的研究起点，不是挑一条最好看的曲线。</p>
    <div class="hero-grid">
      <div class="hero-stat"><b>11</b><span>独立研究方向</span></div>
      <div class="hero-stat"><b>7</b><span>实际运行 demo</span></div>
      <div class="hero-stat"><b>{data_end.date()}</b><span>价格数据截止</span></div>
      <div class="hero-stat"><b>{BASE_COST_BPS:.0f} bps</b><span>基准单边成本</span></div>
    </div>
  </header>

  <section class="section">
    <h2>先说结论</h2>
    <p class="section-lead">对散户最有现实意义的 macro，不是预测下一次 CPI 小数点，而是用公开、慢频、可审计的信息决定“现在该承担哪一种风险”。</p>
    <div class="stat-grid">
      <div class="stat-card"><b>{escape(best_by_sharpe)}</b><span>本次固定规则中最高超现金 Sharpe；不是参数优化冠军</span></div>
      <div class="stat-card"><b>{fmt_pct(ensemble_stats["CAGR"])}</b><span>2012+ 七方向等权篮子 CAGR</span></div>
      <div class="stat-card"><b>{fmt_num(ensemble_stats["ExcessSharpe"])}</b><span>等权篮子超现金 Sharpe</span></div>
      <div class="stat-card"><b>{median_corr:.2f}</b><span>方向间月收益中位相关</span></div>
    </div>
    <div class="callout">
      <strong>最值得继续：</strong>信用金丝雀、FOMC 预公告漂移、实际利率/美元黄金状态。前两者数据时点最干净；黄金状态提供了与股票风险显著不同的收益路径。相关性最低的一对是 <strong>{escape(lowest_corr[0])} × {escape(lowest_corr[1])}</strong>。
    </div>
    <div class="callout warn">
      <strong>不要先上真钱：</strong>这些 demo 没有密封的预注册 holdout。规则虽未做参数网格，但仍是看过经济史后提出的假设。正确下一步是冻结规则、用 ALFRED vintages 重做涉及周度宏观数据的方向，然后纸面跟踪 6–12 个月。
    </div>
  </section>

  <section class="section">
    <h2>数据可行性地图</h2>
    <p class="section-lead">“免费可下载”不等于“能回测”。真正的门槛是发布日期、历史修订、单位变化、ETF 上市时间，以及调整价格是否稳定。</p>
    <div class="scroll">{html_table(demo_rows, index=False)}</div>
    <h3>值得继续发散、但这轮不强行回测</h3>
    <div class="scroll">{html_table(extension_rows, index=False)}</div>
    <div class="callout danger">
      <strong>当前数据坑：</strong>FRED 的 ICE BofA US High Yield OAS 页面说明，自 2026 年 4 月起免费历史只保留近 3 年。因此本报告用 HYG/IEF 可交易价格做代理，而没有把 3 年信用样本外推成“跨周期规律”。同理，完整 VRP、dealer gamma 与商品期货曲线没有可靠免费历史，本轮明确暂缓。
    </div>
  </section>

  <section class="section">
    <h2>七个固定规则 demo</h2>
    <p class="section-lead">全部 long-only、无杠杆。六个方向月末决策并在下一交易日收盘成交；FOMC 方向只在已提前公布的例会决议日持有 SPY。空闲资金按前一可得的 3M T-bill 利率计息。</p>
    <img class="chart" alt="财富曲线" src="data:image/png;base64,{charts["wealth"]}">
    <img class="chart" alt="回撤路径" src="data:image/png;base64,{charts["drawdown"]}">
    <div class="scroll">{html_table(metrics_display, percent_columns={"CAGR","现金CAGR","年化波动","最大回撤","基准CAGR","基准最大回撤"}, number_columns={"超现金Sharpe","年均交易腿","基准超现金Sharpe"})}</div>
    <p class="section-lead">不同策略起始日由最晚的输入决定，因此只能在同一行内与自己的基准比较。横向排名更适合作为“下一步研究优先级”，不适合作为资本配置结论。</p>
  </section>

  <section class="section">
    <h2>独立性比单条曲线更重要</h2>
    <p class="section-lead">宏观方向最容易犯的错，是用七种叙事包装同一个 equity beta。月度相关矩阵帮助识别这个问题。</p>
    <div class="two-col">
      <img class="chart" alt="相关矩阵" src="data:image/png;base64,{charts["correlation"]}">
      <img class="chart" alt="风险收益图" src="data:image/png;base64,{charts["scatter"]}">
    </div>
    <p>信用金丝雀、增长脉冲与趋势广度仍明显共享风险资产 beta；它们不是三个完全独立的 alpha。黄金状态、FOMC 日历和流动性脉冲的路径更独立，但后两者分别面临样本稀疏和 point-in-time 修订问题。等权篮子只是展示分散效果，不含跨袖套再平衡成本，也不是建议权重。</p>
  </section>

  <section class="section">
    <h2>FOMC：最干净的事件型 demo</h2>
    <p class="section-lead">共识别 {fomc_events} 个与 SPY 交易日相交的例行决议日。日历事先公布，避免了宏观指标“观察期 ≠ 发布期”的常见泄漏。策略在前一收盘买入、决议日收盘卖出，并扣两条交易腿。</p>
    <img class="chart" alt="FOMC 事件收益" src="data:image/png;base64,{charts["fomc"]}">
    <p>这类策略的容量对散户足够、交易频率低，但样本量天然有限。最便宜的杀死实验是按 2006–2015、2016–2026 分段，并检查收益是否集中在少数危机会议；若去掉最佳 5 个事件后溢价消失，就不应把它当作稳定 alpha。</p>
  </section>

  <section class="section">
    <h2>稳健性：成本与时期</h2>
    <div class="two-col">
      <div>
        <h3>单边成本敏感度（CAGR）</h3>
        <div class="scroll">{html_table(cost_pivot, percent_columns=set(cost_pivot.columns[1:]))}</div>
      </div>
      <div>
        <h3>宽松时期切片（不是 sealed holdout）</h3>
        <div class="scroll">{html_table(subperiod_display, percent_columns={"CAGR","最大回撤"}, number_columns={"年数","超现金Sharpe"})}</div>
      </div>
    </div>
    <div class="callout">
      月频策略对 4→8 bps 通常不敏感；真正脆弱的是机制与状态定义，而不是佣金。FOMC 每个事件都要付完整往返成本，因而更应检查 8 bps 情景。时期切片只用于暴露 regime dependence，不能冒充事前 holdout。
    </div>
  </section>

  <section class="section">
    <h2>当前信号快照</h2>
    <p class="section-lead">仅反映脚本在 {data_end.date()} 可取得数据上的固定规则输出；不是下单指令。</p>
    <div class="scroll">{html_table(current_signals.rename(columns={"Strategy":"策略","SignalAsOf":"信号日期","Target":"目标","Maturity":"成熟度"}))}</div>
  </section>

  <section class="section">
    <h2>研究卡：从机制到最便宜的下一步</h2>
    <p class="section-lead">评分顺序为新颖度、机制可信度、可测试性、可交易性。高可交易/低新颖的方向是稳健性基线；高新颖/低可交易的方向应诚实 park。</p>
    {idea_cards_html(demos)}
  </section>

  <section class="section">
    <h2>泄漏审计与方法</h2>
    <ol class="method">
      <li><strong>宏观发布时间：</strong>日频 FRED 输入统一滞后 1 个交易日；WALCL 与 TGA 的周三观察值直到周五收盘才可用。正式研究仍须用 ALFRED vintage 数据确认修订影响。</li>
      <li><strong>交易时点：</strong>月末信号在下一交易日收盘成交，新仓从再下一段 close-to-close 收益开始赚钱；不存在同收盘信号吃同收盘收益。</li>
      <li><strong>统计：</strong>仅用滚动 63/200 日变化或均线，不使用全样本 z-score、全样本分位数或事后调参。</li>
      <li><strong>现金门槛：</strong>未部署资金按前一可得 DTB3 折算的日收益计息；Sharpe 使用策略减现金后的日收益。</li>
      <li><strong>摩擦：</strong>基准单边 4 bps，按实际非现金买卖名义金额收费；另给 0/8 bps 敏感度。</li>
      <li><strong>幸存者与代理偏差：</strong>ETF 都是现存产品；报告明确接受 ETF 存活偏差、基金费、跟踪误差和 yfinance 数据稳定性限制。DBC/CPER 还混入期货展期。</li>
      <li><strong>尚未通过：</strong>Fed 净流动性没有使用逐期 vintage，故结论为 <em>fix-then-rerun</em>；其余 demo 在实现层面未发现阻断型前视，但整体仍是探索性研究。</li>
    </ol>
  </section>

  <section class="section">
    <h2>来源与复现</h2>
    <ul>
      <li>价格：<a href="https://ranaroussi.github.io/yfinance/reference/index.html">yfinance API 文档</a>；使用自动调整收盘价。yfinance 无数据 SLA，正式监控应增加第二来源校验。</li>
      <li>FRED：<a href="https://fred.stlouisfed.org/docs/api/fred/series_observations.html">series observations</a>；修订审计：<a href="https://fred.stlouisfed.org/docs/api/fred/series_vintagedates.html">vintage dates / ALFRED</a>。</li>
      <li>利率与美元：<a href="https://fred.stlouisfed.org/series/DFII10">DFII10</a>、<a href="https://fred.stlouisfed.org/series/T10YIE">T10YIE</a>、<a href="https://fred.stlouisfed.org/series/T10Y2Y">T10Y2Y</a>、<a href="https://fred.stlouisfed.org/series/DTWEXBGS">DTWEXBGS</a>、<a href="https://fred.stlouisfed.org/series/DTB3">DTB3</a>。</li>
      <li>流动性：<a href="https://fred.stlouisfed.org/series/WALCL">WALCL</a>、<a href="https://fred.stlouisfed.org/series/WTREGEN">WTREGEN</a>、<a href="https://fred.stlouisfed.org/series/RRPONTSYD">RRPONTSYD</a>。</li>
      <li>事件日：<a href="https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm">Federal Reserve FOMC calendar</a> 与 <a href="https://www.federalreserve.gov/monetarypolicy/fomc_historical_year.htm">historical materials by year</a>。</li>
      <li>信用数据限制：<a href="https://fred.stlouisfed.org/series/BAMLH0A0HYM2">ICE BofA HY OAS</a> 页面说明 2026-04 起免费历史仅含 3 年。</li>
    </ul>
    <p>复现入口：<code>scripts/retail_macro_strategy_lab.py</code>。输出包含逐日收益、指标、成本敏感度、时期切片、相关矩阵、FOMC 日历与本 HTML。</p>
  </section>

  <div class="footer">Generated by alpha_lab on {datetime.now().date()} · Research only · Not investment advice</div>
</main>
</body>
</html>"""


def main() -> None:
    """Run the demos, persist machine-readable artifacts, and render the report."""
    prices, fred = download_data()
    scheduled_dates = scrape_fomc_calendar()
    demos, cash = build_demos(
        prices,
        fred,
        scheduled_dates,
        cost_bps=BASE_COST_BPS,
    )
    metrics = metrics_table(demos)
    ensemble = ensemble_returns(demos)
    ensemble_cash = cash.reindex(ensemble.index)
    ensemble_stats = stats_row(ensemble, ensemble_cash)
    subperiods = subperiod_table(demos)
    correlations = monthly_correlation(demos)
    signals = current_signal_table(demos)
    inventory = data_inventory(prices, fred)

    def builder(cost: float) -> list[Demo]:
        built, _ = build_demos(prices, fred, scheduled_dates, cost_bps=cost)
        return built

    cost_sensitivity = cost_sensitivity_table(builder)
    charts = build_charts(
        demos,
        ensemble,
        correlations,
        metrics,
        scheduled_dates,
        prices,
    )
    fomc_events = len(scheduled_dates.intersection(prices.index))
    html = render_report(
        demos,
        metrics,
        ensemble_stats,
        inventory,
        correlations,
        subperiods,
        cost_sensitivity,
        signals,
        charts,
        data_end=prices.index.max(),
        fomc_events=fomc_events,
    )

    returns = pd.concat(
        {demo.slug: demo.returns for demo in demos},
        axis=1,
        sort=False,
    ).sort_index()
    returns["ensemble_2012"] = ensemble
    benchmark_returns = pd.concat(
        {demo.slug: demo.benchmark_returns for demo in demos},
        axis=1,
        sort=False,
    ).sort_index()
    fomc_frame = pd.DataFrame(
        {
            "scheduled_date": scheduled_dates,
            "in_price_sample": scheduled_dates.isin(prices.index),
        }
    )

    metrics.to_csv(OUT / "demo_metrics.csv")
    returns.to_parquet(OUT / "demo_returns.parquet")
    benchmark_returns.to_parquet(OUT / "benchmark_returns.parquet")
    cost_sensitivity.to_csv(OUT / "cost_sensitivity.csv", index=False)
    subperiods.to_csv(OUT / "subperiod_metrics.csv", index=False)
    correlations.to_csv(OUT / "monthly_correlation.csv")
    signals.to_csv(OUT / "current_signals.csv", index=False)
    inventory.to_csv(OUT / "data_inventory.csv", index=False)
    fomc_frame.to_csv(OUT / "fomc_calendar.csv", index=False)
    ensemble_meta = {
        key: None if pd.isna(value) else value
        for key, value in ensemble_stats.items()
    }
    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "price_start": prices.index.min().date().isoformat(),
        "price_end": prices.index.max().date().isoformat(),
        "fred_end": fred.index.max().date().isoformat(),
        "base_one_way_cost_bps": BASE_COST_BPS,
        "strategy_count": len(demos),
        "idea_direction_count": len(inventory),
        "fomc_events_in_sample": fomc_events,
        "ensemble_stats": ensemble_meta,
        "leakage_verdict": {
            "Fed 净流动性脉冲": "fix-then-rerun with ALFRED vintages",
            "other_demos": "no blocker found; exploratory, not sealed holdout",
        },
    }
    (OUT / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    REPORT.write_text(html, encoding="utf-8")

    print(f"Report: {REPORT}")
    print(f"Results: {OUT}")
    print(f"Strategies: {len(demos)}")
    print(
        "Ensemble:",
        {
            key: round(value, 4) if isinstance(value, float) else value
            for key, value in ensemble_stats.items()
        },
    )


if __name__ == "__main__":
    main()
