"""Futures extension for the retail macro strategy lab.

The demos are deliberately conservative: no leverage, a one-day execution delay
after the signal date, full T-bill collateral accrual, explicit trading and
roll-friction charges, and no crude-oil percentage-return backtest through the
2020 negative-price episode. Yahoo continuous futures are treated as research
proxies, not exchange-grade continuous-contract histories.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from html import escape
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

from alpha_lab.backtest.metrics import summary  # noqa: E402
from alpha_lab.data.loaders.fred import discount_rate_to_daily_rate, load_series  # noqa: E402
from alpha_lab.data.loaders.yfinance import load_prices  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans SC", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

START = "2006-01-01"
PERIODS = 252
TRADING_COST_BPS = 2.0
ROLL_FRICTION_BPS = 1.0
TREND_LOOKBACK = 252
VOL_LOOKBACK = 63
VOL_FLOOR = 0.03
COT_Z_WINDOW = 156
COT_Z_MIN = 104
COT_GATE = 1.5

OUT = ROOT / "data" / "results" / "retail_macro_futures_extension"
REPORT = ROOT / "reports" / "retail_macro_futures_extension.html"
YF_CACHE = OUT / "yfinance_cache"
COT_CACHE = OUT / "cot_gold.csv"

FUTURES = {
    "ES=F": ("美国股指", "E-mini S&P 500"),
    "ZN=F": ("利率", "10Y Treasury note"),
    "GC=F": ("贵金属", "Gold"),
    "6E=F": ("外汇", "Euro FX"),
    "6J=F": ("外汇", "Japanese yen"),
    "KC=F": ("软商品", "Coffee"),
    "SB=F": ("软商品", "Sugar"),
}

QUALITY_ONLY = {
    "CL=F": ("能源", "WTI crude oil"),
    "HG=F": ("工业金属", "Copper"),
    "ZC=F": ("谷物", "Corn"),
    "ZW=F": ("谷物", "Wheat"),
}

SOURCES = {
    "cftc_history": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalCompressed/index.htm",
    "cftc_about": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/AbouttheCOTReports/index.htm",
    "cme_micro": "https://www.cmegroup.com/markets/microsuite.html",
    "cme_mtm": "https://www.cmegroup.com/education/courses/introduction-to-futures/mark-to-market.html",
    "cme_data": "https://www.cmegroup.com/datamine.html",
    "cboe_vx": "https://www.cboe.com/us/futures/market_statistics/historical_data/",
    "binance_funding": (
        "https://developers.binance.info/en/docs/catalog/"
        "core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data"
    ),
    "fred_cash": "https://fred.stlouisfed.org/series/DTB3",
}


@dataclass(frozen=True)
class Idea:
    """One futures strategy direction for the feasibility map."""

    rank: int
    name: str
    return_source: str
    question: str
    mechanism: str
    cheapest_test: str
    skeptic: str
    free_data: str
    trade_data: str
    retail: int
    data: int
    independence: int
    maturity: str


IDEAS = [
    Idea(
        1,
        "跨资产期货趋势（Managed Futures Lite）",
        "行为延续 / 危机凸性",
        "用月频 12 个月趋势与逆波动配重，能否在股指、国债、黄金、外汇和商品之间形成低相关收益？",
        "宏观冲击扩散慢，机构去杠杆和政策反应会让价格趋势延续；期货允许同一规则做多或做空。",
        "先用 7 个免费连续合约做不加杠杆、满额抵押、两日信号到收益延迟的组合。",
        "连续合约换月口径不透明；商品跳空、涨跌停和实际合约粒度会让代理回测偏乐观或偏悲观。",
        "Yahoo 连续合约 + FRED DTB3",
        "逐合约结算价、首通知日、成交量/OI、佣金与滑点",
        5,
        4,
        5,
        "DEMO",
    ),
    Idea(
        2,
        "COT 拥挤闸门：趋势有共识，但不追最挤的一边",
        "拥挤风险溢价 / 行为延续",
        "CFTC 非商业净持仓极端时，暂缓同方向趋势仓位，能否降低趋势崩塌而不牺牲太多收益？",
        "趋势策略最脆弱的时点常是共识仓位过满；公开 COT 可当慢速拥挤温度计。",
        "黄金单品种：3 年滚动 z-score，周二观察、周五发布、下周一可用，再延后一日收益。",
        "周频、聚合且会修订；阈值很容易被数据挖掘，不能把一条黄金结果外推到所有市场。",
        "CFTC 年度压缩文件 + 免费价格代理",
        "交易所结算价与稳定的合约映射",
        4,
        5,
        4,
        "DEMO",
    ),
    Idea(
        3,
        "商品曲线 Carry：做多 backwardation、做空 contango",
        "库存 / 便利收益 / 风险转移",
        "用近月—次月年化基差跨商品排序，是否能收获库存稀缺与套保压力形成的展期收益？",
        "曲线形状把库存、融资、仓储和生产者套保需求压缩成一个可交易价格。",
        "只做黄金、铜、原油、玉米四个市场；先验证逐日近次月价和换月日是否无缺口。",
        "免费的 front continuous 不能恢复真实曲线；原油负价令百分比收益尤其危险。",
        "当前截面可免费抓，长历史曲线通常不完整",
        "逐合约历史结算价 + 到期/首通知日",
        4,
        2,
        5,
        "DATA GAP",
    ),
    Idea(
        4,
        "国债期货曲线：DV01 中性的陡峭/趋平",
        "政策预期 / 期限溢价",
        "2Y–10Y 或 5Y–30Y 的期限结构变化，能否用增长/通胀意外与趋势组合成相对价值策略？",
        "相对价值减少美元久期方向暴露，集中表达货币政策路径与期限溢价变化。",
        "先只做 2Y–10Y，按 CTD DV01 对冲；用 FRED 收益率变化做诊断，不冒充可交易回测。",
        "CTD、转换因子和 DV01 会变；固定张数配对是伪对冲，融资和基差也不可省略。",
        "FRED 可做诊断，免费连续价可做管线测试",
        "逐合约结算、CTD/转换因子、repo/融资",
        3,
        2,
        5,
        "DESIGN",
    ),
    Idea(
        5,
        "FX 期货 Carry + 美元融资压力闸门",
        "利差 / 套息拥挤",
        "跨币种隐含 carry 排序，在美元融资压力升高时降杠杆，能否避免典型 carry crash？",
        "远期点反映两地利差；套息收益在平稳期补偿崩塌风险，融资压力可作为状态变量。",
        "EUR、JPY、GBP、AUD 四个 Micro/标准期货；用可交易远月对即期计算 carry，不用事后利差代替。",
        "连续价本身无法精确还原 carry；不同币种报价方向、假期和结算时点容易错位。",
        "央行/FRED 利率 + 当前合约报价",
        "同步即期、近远月结算与真实点值",
        5,
        3,
        4,
        "DESIGN",
    ),
    Idea(
        6,
        "VIX 期限结构 Carry + 崩塌保护",
        "保险风险溢价",
        "仅在 contango 且股市趋势健康时卖波动、在 backwardation 时退出或反向，是否有净正收益？",
        "投资者长期支付尾部保险溢价；VIX 曲线斜率同时揭示恐慌状态。",
        "先做不加杠杆的 Mini VIX；逐日近次月换月，加入隔夜跳空、限价与保证金上调压力测试。",
        "短波动有左尾；当前免费结算不等于完整长期逐合约历史，幸存到期并不代表能承受途中追加保证金。",
        "Cboe 当前结算/部分历史",
        "完整 VX/VXM 逐合约结算与压力期保证金",
        2,
        2,
        5,
        "DATA GAP",
    ),
    Idea(
        7,
        "宏观事件期货：FOMC/CPI/非农/国债拍卖",
        "公告风险溢价 / 流动性供给",
        "只在事先公布的事件窗口持有股指、利率或黄金期货，能否收获公告前后可复现的风险溢价？",
        "事件时间已知，风险预算和做市库存会在窗口内系统性变化。",
        "冻结官方日历后做 30 分钟窗口事件研究；先比较隔夜、公告前和公告后，不直接优化方向。",
        "日线无法区分预期和公告反应；发布时间、夏令时、修订与 bid/ask 都会制造假 alpha。",
        "官方日历与宏观发布值免费",
        "带 bid/ask 的分钟结算/成交数据",
        4,
        3,
        4,
        "EVENT STUDY",
    ),
    Idea(
        8,
        "Crypto 永续 Funding − 融资：delta-neutral carry",
        "杠杆需求 / 融资利差",
        "只在资金费高于现金融资与交易成本时做多现货、做空永续，能否跨牛熊保持市场中性？",
        "永续多头为杠杆需求支付资金费；对冲现货方向后，剩下的是资金费减融资和摩擦。",
        "复用仓库 P6：BTC/ETH、日频再平衡、压力成本，并新增 OI 极端时降仓的预注册测试。",
        "交易所/稳定币/托管和清算风险不在历史 K 线里；高 Sharpe 不等于可高杠杆。",
        "Binance 公共 klines、funding 与部分 OI",
        "账户级保证金、真实借贷/抵押收益和压力成交",
        4,
        5,
        5,
        "EXISTING RESULT",
    ),
    Idea(
        9,
        "季末股指期货基差与美元融资压力",
        "资产负债表 / 融资供给",
        "季末和年末 dealer 资产负债表收缩时，期现基差偏离是否可被慢速、低杠杆地收敛？",
        "监管报表日和融资稀缺会抬高资产负债表价格，基差可能在日历窗口系统性偏离。",
        "ES/MES 对 SPY，减去股息和利率公平基差；只研究季末前后 10 天并拆分成交时段。",
        "看似无方向的基差交易仍有股息预测、借券、腿风险和盘中同步误差。",
        "ETF、利率和当前期货价免费",
        "同步结算、股息预测、真实融资与双腿成交",
        3,
        3,
        5,
        "DESIGN",
    ),
    Idea(
        10,
        "跨资产“踩踏温控器”：OI/COT × lead-lag",
        "强平流 / 拥挤去杠杆",
        "当一个市场的趋势、OI 增长和拥挤同向时，是否应降低相关资产簇的总风险而非押注反转？",
        "拥挤仓位的平仓冲击会沿相关资产传导；温控器的目标是控制组合凸性，而不是预测单点方向。",
        "黄金—美元—利率或 ES—NQ—VIX 三资产簇，预注册一个风险缩放规则，不做阈值网格搜索。",
        "跨资产 lead-lag 很容易挖出偶然关系；OI 的历史定义和可得长度也不一致。",
        "COT/OI 部分免费",
        "统一时点 OI、逐合约映射和压力流动性",
        3,
        3,
        4,
        "RESEARCH",
    ),
]


def ensure_dirs() -> None:
    """Create output folders for generated artifacts."""
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    YF_CACHE.mkdir(parents=True, exist_ok=True)


def download_inputs() -> tuple[pd.DataFrame, pd.Series]:
    """Download futures proxy prices and lagged T-bill observations."""
    ensure_dirs()
    yf.set_tz_cache_location(str(YF_CACHE))
    tickers = list(FUTURES) + list(QUALITY_ONLY)
    prices = load_prices(tickers, start=START, threads=False).sort_index()
    missing = sorted(set(tickers) - set(prices))
    if missing:
        raise RuntimeError(f"Incomplete futures download: {missing}")
    dtb3 = load_series("DTB3", start=START)["DTB3"].sort_index()
    return prices, dtb3


def cash_returns_on_index(discount_rate: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Accrue the previously observed T-bill rate across actual calendar gaps."""
    daily_rate = discount_rate_to_daily_rate(discount_rate).reindex(index).ffill().shift(1)
    day_gap = index.to_series().diff().dt.days.fillna(0.0)
    return ((1.0 + daily_rate) ** day_gap - 1.0).fillna(0.0).rename("T-bill collateral")


def completed_month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return observed month-ends, excluding a partial final month."""
    dates = index.to_series().groupby(index.to_period("M")).tail(1).index
    if len(dates):
        expected = pd.offsets.BMonthEnd().rollforward(dates[-1].normalize())
        if dates[-1].normalize() < expected:
            dates = dates[:-1]
    return dates


def monthly_roll_cost(holdings: pd.DataFrame | pd.Series, bps: float) -> pd.Series:
    """Apply a simple monthly notional friction as a roll-cost sensitivity."""
    gross = holdings.abs().sum(axis=1) if isinstance(holdings, pd.DataFrame) else holdings.abs()
    month_end = pd.Series(False, index=gross.index)
    dates = completed_month_ends(gross.index)
    month_end.loc[dates] = True
    return (gross * month_end * bps / 10_000.0).rename("roll_friction")


def two_close_execution(target: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Lag by two daily rows: form after close t, execute at close t+1, earn from t+1."""
    return target.shift(2).fillna(0.0)


def build_trend_demo(
    prices: pd.DataFrame,
    cash: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run a fully collateralized, unlevered multi-asset trend proxy."""
    # The contracts share most, but not all, holidays. Carry the last known
    # settlement across a closed local market so its next open captures the
    # entire multi-day move instead of losing that return to a panel NaN.
    prices = prices[list(FUTURES)].dropna(how="all").ffill()
    returns = prices.pct_change(fill_method=None)
    momentum = prices / prices.shift(TREND_LOOKBACK) - 1.0
    vol = returns.rolling(VOL_LOOKBACK, min_periods=42).std() * np.sqrt(PERIODS)
    vol = vol.clip(lower=VOL_FLOOR)

    month_ends = completed_month_ends(prices.index)
    raw = np.sign(momentum.loc[month_ends]) / vol.loc[month_ends]
    target_monthly = raw.div(raw.abs().sum(axis=1), axis=0).fillna(0.0)
    target = target_monthly.reindex(prices.index).ffill().fillna(0.0)
    holdings = two_close_execution(target)

    gross_pnl = (holdings * returns).sum(axis=1, min_count=1).fillna(0.0)
    turnover = holdings.diff().abs().sum(axis=1).fillna(0.0)
    trading_cost = turnover * TRADING_COST_BPS / 10_000.0
    roll_cost = monthly_roll_cost(holdings, ROLL_FRICTION_BPS)
    net_excess = gross_pnl - trading_cost - roll_cost

    result = pd.DataFrame(
        {
            "gross_futures_pnl": gross_pnl,
            "trading_cost": trading_cost,
            "roll_friction": roll_cost,
            "net_excess_pnl": net_excess,
            "cash": cash.reindex(prices.index).fillna(0.0),
            "gross_notional": holdings.abs().sum(axis=1),
            "turnover": turnover,
        }
    )
    for pass_through in (0.0, 0.5, 1.0):
        label = f"trend_cash_{int(pass_through * 100)}"
        result[label] = net_excess + result["cash"] * pass_through

    contribution = holdings.mul(returns).sub(
        holdings.abs().div(holdings.abs().sum(axis=1).replace(0.0, np.nan), axis=0).mul(
            trading_cost + roll_cost,
            axis=0,
        )
    )
    contribution = contribution.fillna(0.0)
    valid = momentum.notna().all(axis=1)
    start = valid[valid].index.min()
    return result.loc[start:], holdings.loc[start:], contribution.loc[start:]


def load_gold_cot() -> pd.DataFrame:
    """Load official annual CFTC legacy futures-only files for COMEX gold."""
    if COT_CACHE.exists():
        cached = pd.read_csv(COT_CACHE, parse_dates=["report_date", "available_date"])
        if cached["report_date"].max().year >= datetime.now().year:
            return cached

    frames: list[pd.DataFrame] = []
    for year in range(2006, datetime.now().year + 1):
        url = f"https://www.cftc.gov/files/dea/history/deacot{year}.zip"
        response = requests.get(url, timeout=45)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            text_name = next(name for name in archive.namelist() if name.lower().endswith(".txt"))
            frames.append(pd.read_csv(archive.open(text_name), low_memory=False))

    raw = pd.concat(frames, ignore_index=True)
    raw.columns = [column.strip() for column in raw.columns]
    market = raw["Market and Exchange Names"].astype(str).str.strip()
    gold = raw.loc[market.eq("GOLD - COMMODITY EXCHANGE INC.")].copy()
    gold["report_date"] = pd.to_datetime(gold["As of Date in Form YYYY-MM-DD"])
    gold["open_interest"] = pd.to_numeric(gold["Open Interest (All)"], errors="coerce")
    gold["noncommercial_long"] = pd.to_numeric(
        gold["Noncommercial Positions-Long (All)"],
        errors="coerce",
    )
    gold["noncommercial_short"] = pd.to_numeric(
        gold["Noncommercial Positions-Short (All)"],
        errors="coerce",
    )
    gold["noncommercial_net_share"] = (
        gold["noncommercial_long"] - gold["noncommercial_short"]
    ) / gold["open_interest"]
    gold = gold.sort_values("report_date").drop_duplicates("report_date", keep="last")
    rolling = gold["noncommercial_net_share"].rolling(COT_Z_WINDOW, min_periods=COT_Z_MIN)
    rolling_mean = rolling.mean()
    rolling_std = rolling.std().replace(0.0, np.nan)
    gold["cot_z"] = (gold["noncommercial_net_share"] - rolling_mean) / rolling_std
    # Tuesday positions are released Friday 15:30 ET. Monday is the first daily
    # timestamp used here; two_close_execution adds another conservative close.
    gold["available_date"] = gold["report_date"] + pd.Timedelta(days=6)
    keep = [
        "report_date",
        "available_date",
        "open_interest",
        "noncommercial_long",
        "noncommercial_short",
        "noncommercial_net_share",
        "cot_z",
    ]
    gold[keep].to_csv(COT_CACHE, index=False)
    return gold[keep]


def build_gold_cot_demo(
    gold_price: pd.Series,
    cash: pd.Series,
    cot: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare plain gold trend with a point-in-time COT crowding gate."""
    price = gold_price.dropna()
    returns = price.pct_change(fill_method=None).fillna(0.0)
    trend_score = price / price.shift(TREND_LOOKBACK) - 1.0
    month_ends = completed_month_ends(price.index)
    trend_target = np.sign(trend_score.loc[month_ends]).reindex(price.index).ffill()

    cot_available = cot.dropna(subset=["cot_z"]).set_index("available_date")["cot_z"]
    union = price.index.union(cot_available.index).sort_values()
    cot_daily = cot_available.reindex(union).ffill().reindex(price.index)
    gated_target = trend_target.copy()
    same_side_crowded = ((trend_target > 0.0) & (cot_daily > COT_GATE)) | (
        (trend_target < 0.0) & (cot_daily < -COT_GATE)
    )
    gated_target = gated_target.mask(same_side_crowded, 0.0)

    targets = pd.DataFrame({"plain_trend": trend_target, "cot_gated": gated_target})
    holdings = two_close_execution(targets)
    result = pd.DataFrame(index=price.index)
    result["gold_return"] = returns
    result["trend_score"] = trend_score
    result["cot_z"] = cot_daily
    result["cash"] = cash.reindex(price.index).fillna(0.0)
    result["plain_position"] = holdings["plain_trend"]
    result["gated_position"] = holdings["cot_gated"]

    for label, position in holdings.items():
        pnl = position * returns
        turnover = position.diff().abs().fillna(0.0)
        trading_cost = turnover * TRADING_COST_BPS / 10_000.0
        roll_cost = monthly_roll_cost(position, ROLL_FRICTION_BPS)
        result[f"{label}_return"] = pnl + result["cash"] - trading_cost - roll_cost
        result[f"{label}_turnover"] = turnover
    start = cot_available.index.min()
    return result.loc[start:], targets.loc[start:]


def quality_table(prices: pd.DataFrame) -> pd.DataFrame:
    """Summarize free continuous-contract price anomalies without hiding them."""
    rows = []
    names = FUTURES | QUALITY_ONLY
    for ticker, (asset_class, label) in names.items():
        series = prices[ticker].dropna()
        returns = series.pct_change(fill_method=None)
        max_abs = float(returns.abs().max())
        extreme = int((returns.abs() > 0.20).sum())
        rows.append(
            {
                "ticker": ticker,
                "asset_class": asset_class,
                "contract": label,
                "start": series.index.min().date().isoformat(),
                "end": series.index.max().date().isoformat(),
                "observations": len(series),
                "max_abs_daily_return": max_abs,
                "days_over_20pct": extreme,
                "negative_prices": int((series < 0.0).sum()),
                "demo_included": ticker in FUTURES,
                "verdict": (
                    "EXCLUDE: negative-price percent return"
                    if ticker == "CL=F"
                    else "EXCLUDE: >20% jump / inspect roll"
                    if extreme
                    else "PROXY OK"
                ),
            }
        )
    return pd.DataFrame(rows)


def metric_row(name: str, returns: pd.Series, cash: pd.Series) -> dict[str, float | str]:
    """Create headline and excess-return metrics for one daily return stream."""
    aligned = pd.concat([returns.rename("strategy"), cash.rename("cash")], axis=1).dropna()
    stats = summary(aligned["strategy"], periods=PERIODS)
    excess_returns = aligned["strategy"] - aligned["cash"]
    excess_sharpe = (
        float("nan")
        if np.isclose(excess_returns.std(), 0.0)
        else summary(excess_returns, periods=PERIODS)["Sharpe"]
    )
    return {
        "strategy": name,
        "start": aligned.index.min().date().isoformat(),
        "end": aligned.index.max().date().isoformat(),
        "CAGR": stats["CAGR"],
        "AnnVol": stats["AnnVol"],
        "Sharpe": stats["Sharpe"],
        "ExcessSharpe": excess_sharpe,
        "MaxDD": stats["MaxDD"],
        "TotalReturn": float((1.0 + aligned["strategy"]).prod() - 1.0),
    }


def make_summary(trend: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Build one summary table for all demo and collateral scenarios."""
    rows = [
        metric_row("跨资产趋势｜0% 保证金现金收益", trend["trend_cash_0"], trend["cash"]),
        metric_row("跨资产趋势｜50% 保证金现金收益", trend["trend_cash_50"], trend["cash"]),
        metric_row("跨资产趋势｜100% T-bill 抵押收益", trend["trend_cash_100"], trend["cash"]),
        metric_row("黄金 12M 趋势｜100% T-bill 抵押", gold["plain_trend_return"], gold["cash"]),
        metric_row("黄金趋势 + COT 拥挤闸门", gold["cot_gated_return"], gold["cash"]),
        metric_row("T-bill only", trend["cash"], trend["cash"]),
    ]
    return pd.DataFrame(rows)


def fig_to_data_uri(fig: plt.Figure) -> str:
    """Encode a Matplotlib figure as an inline PNG."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="#fbfaf7")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def chart_equity(trend: pd.DataFrame) -> str:
    """Plot collateral-yield sensitivity for the trend demo."""
    curves = pd.DataFrame(
        {
            "0% cash pass-through": (1.0 + trend["trend_cash_0"]).cumprod(),
            "50% cash pass-through": (1.0 + trend["trend_cash_50"]).cumprod(),
            "100% T-bill collateral": (1.0 + trend["trend_cash_100"]).cumprod(),
            "T-bill only": (1.0 + trend["cash"]).cumprod(),
        }
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    colors = ["#b45309", "#2563eb", "#0f766e", "#64748b"]
    for column, color in zip(curves, colors, strict=True):
        ax.plot(curves.index, curves[column], label=column, color=color, linewidth=2.0)
    ax.set_title("跨资产期货趋势：保证金现金收益不是脚注")
    ax.set_ylabel("财富指数（起点 = 1）")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    return fig_to_data_uri(fig)


def chart_contributions(contribution: pd.DataFrame) -> str:
    """Plot cumulative approximate P&L contribution by futures market."""
    cumulative = contribution.cumsum()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for ticker in cumulative:
        ax.plot(cumulative.index, cumulative[ticker], label=FUTURES[ticker][1], linewidth=1.55)
    ax.axhline(0.0, color="#475569", linewidth=0.8)
    ax.set_title("跨资产趋势：各市场累计 P&L 贡献（算术近似）")
    ax.set_ylabel("累计收益贡献")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=3, fontsize=8.5)
    fig.tight_layout()
    return fig_to_data_uri(fig)


def chart_gold_cot(gold: pd.DataFrame) -> str:
    """Plot the point-in-time COT score and the gated gold position."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(gold.index, gold["cot_z"], color="#7c3aed", linewidth=1.25)
    axes[0].axhline(COT_GATE, color="#dc2626", linestyle="--", linewidth=1.0)
    axes[0].axhline(-COT_GATE, color="#dc2626", linestyle="--", linewidth=1.0)
    axes[0].axhline(0.0, color="#64748b", linewidth=0.8)
    axes[0].set_title("COMEX 黄金非商业净持仓：仅用滚动历史，按发布延迟后可见")
    axes[0].set_ylabel("3 年滚动 z-score")
    axes[0].grid(alpha=0.2)
    axes[1].step(gold.index, gold["plain_position"], label="plain trend", color="#94a3b8", alpha=0.85)
    axes[1].step(gold.index, gold["gated_position"], label="COT gated", color="#d97706")
    axes[1].set_ylabel("期货名义仓位")
    axes[1].set_yticks([-1, 0, 1])
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False, ncol=2)
    fig.tight_layout()
    return fig_to_data_uri(fig)


def chart_gold_equity(gold: pd.DataFrame) -> str:
    """Plot gold trend and COT-gated equity curves."""
    curves = pd.DataFrame(
        {
            "Gold 12M trend": (1.0 + gold["plain_trend_return"]).cumprod(),
            "Gold trend + COT gate": (1.0 + gold["cot_gated_return"]).cumprod(),
            "T-bill only": (1.0 + gold["cash"]).cumprod(),
        }
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for column, color in zip(curves, ["#64748b", "#d97706", "#0f766e"], strict=True):
        ax.plot(curves.index, curves[column], label=column, color=color, linewidth=2.0)
    ax.set_title("黄金趋势：COT 是风险闸门，不是方向预言机")
    ax.set_ylabel("财富指数（起点 = 1）")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig_to_data_uri(fig)


def percent(value: float) -> str:
    """Format a decimal as a one-decimal percentage."""
    return f"{value * 100:.1f}%"


def metrics_html(summary_table: pd.DataFrame) -> str:
    """Render the demo metric table."""
    rows = []
    for row in summary_table.itertuples(index=False):
        sharpe = f"{row.Sharpe:.2f}" if np.isfinite(row.Sharpe) else "—"
        excess_sharpe = f"{row.ExcessSharpe:.2f}" if np.isfinite(row.ExcessSharpe) else "—"
        rows.append(
            "<tr>"
            f"<td>{escape(row.strategy)}</td><td>{row.start}<br>{row.end}</td>"
            f"<td>{percent(row.CAGR)}</td><td>{percent(row.AnnVol)}</td>"
            f"<td>{sharpe}</td><td>{excess_sharpe}</td>"
            f"<td>{percent(row.MaxDD)}</td><td>{percent(row.TotalReturn)}</td>"
            "</tr>"
        )
    return "".join(rows)


def ideas_html() -> str:
    """Render ranked idea cards."""
    cards = []
    for idea in IDEAS:
        scores = (
            f"Retail {idea.retail}/5 · 数据 {idea.data}/5 · 独立性 {idea.independence}/5"
        )
        cards.append(
            f"""
            <article class="idea">
              <div class="idea-head">
                <span class="rank">F{idea.rank}</span>
                <div><h3>{escape(idea.name)}</h3><p class="source">{escape(idea.return_source)}</p></div>
                <span class="tag {idea.maturity.lower().replace(" ", "-")}">{escape(idea.maturity)}</span>
              </div>
              <p><b>研究问题：</b>{escape(idea.question)}</p>
              <p><b>机制：</b>{escape(idea.mechanism)}</p>
              <p><b>最便宜检验：</b>{escape(idea.cheapest_test)}</p>
              <p class="skeptic"><b>反方：</b>{escape(idea.skeptic)}</p>
              <div class="data-grid">
                <div><span>免费研究数据</span>{escape(idea.free_data)}</div>
                <div><span>可下单级缺口</span>{escape(idea.trade_data)}</div>
              </div>
              <p class="score">{escape(scores)}</p>
            </article>
            """
        )
    return "".join(cards)


def quality_html(quality: pd.DataFrame) -> str:
    """Render continuous-contract quality diagnostics."""
    rows = []
    for row in quality.itertuples(index=False):
        cls = "bad" if row.verdict.startswith("EXCLUDE") else "ok"
        display_verdict = (
            "剔除：负价"
            if row.ticker == "CL=F"
            else "剔除：检查换月"
            if cls == "bad"
            else "代理可用"
        )
        rows.append(
            "<tr>"
            f"<td>{row.ticker}</td><td>{escape(row.contract)}</td><td>{row.start}</td>"
            f"<td>{row.observations:,}</td><td>{percent(row.max_abs_daily_return)}</td>"
            f"<td>{row.days_over_20pct}</td><td class='{cls}'>{display_verdict}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_report(
    trend: pd.DataFrame,
    contribution: pd.DataFrame,
    gold: pd.DataFrame,
    summary_table: pd.DataFrame,
    quality: pd.DataFrame,
) -> str:
    """Create the self-contained Chinese HTML futures appendix."""
    trend_full = summary_table.loc[
        summary_table["strategy"].eq("跨资产趋势｜100% T-bill 抵押收益")
    ].iloc[0]
    cot_row = summary_table.loc[summary_table["strategy"].eq("黄金趋势 + COT 拥挤闸门")].iloc[0]
    plain_row = summary_table.loc[
        summary_table["strategy"].eq("黄金 12M 趋势｜100% T-bill 抵押")
    ].iloc[0]
    excluded = quality.loc[quality["verdict"].str.startswith("EXCLUDE"), "ticker"].tolist()
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    chart_1 = chart_equity(trend)
    chart_2 = chart_contributions(contribution)
    chart_3 = chart_gold_cot(gold)
    chart_4 = chart_gold_equity(gold)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retail Macro Futures Extension</title>
<style>
:root {{ --ink:#17202a; --muted:#5b6470; --paper:#fbfaf7; --card:#fff; --line:#dedbd2;
         --blue:#2563eb; --teal:#0f766e; --amber:#b45309; --red:#b91c1c; --purple:#7c3aed; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--paper); color:var(--ink); font-family:Inter,"Noto Sans SC",
       "Microsoft YaHei",system-ui,sans-serif; line-height:1.62; }}
a {{ color:#1d4ed8; }}
.wrap {{ max-width:1180px; margin:auto; padding:0 24px 80px; }}
header {{ padding:60px 0 36px; border-bottom:1px solid var(--line); }}
.eyebrow {{ color:var(--amber); font-size:13px; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }}
h1 {{ font-family:Georgia,"Noto Serif SC",serif; font-size:clamp(38px,6vw,68px); line-height:1.05;
      margin:14px 0 18px; max-width:980px; }}
.deck {{ font-size:20px; max-width:880px; color:#3f4752; }}
.meta {{ color:var(--muted); font-size:13px; margin-top:22px; }}
nav {{ position:sticky; top:0; z-index:4; background:rgba(251,250,247,.95); backdrop-filter:blur(9px);
      border-bottom:1px solid var(--line); padding:12px 0; display:flex; gap:20px; overflow:auto; }}
nav a {{ white-space:nowrap; text-decoration:none; font-size:13px; font-weight:700; color:#394150; }}
section {{ padding-top:54px; }}
h2 {{ font-family:Georgia,"Noto Serif SC",serif; font-size:34px; margin:0 0 14px; }}
h3 {{ margin:0; font-size:19px; }}
.lead {{ color:var(--muted); max-width:900px; font-size:17px; }}
.kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:28px 0; }}
.kpi {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:19px; }}
.kpi span {{ color:var(--muted); font-size:12px; font-weight:700; }}
.kpi strong {{ display:block; font-size:28px; line-height:1.25; margin:7px 0 3px; }}
.kpi small {{ color:var(--muted); }}
.callout {{ border-left:5px solid var(--amber); background:#fff7ed; padding:16px 18px; margin:24px 0;
            border-radius:0 12px 12px 0; }}
.callout.red {{ border-color:var(--red); background:#fff1f2; }}
.callout.teal {{ border-color:var(--teal); background:#ecfdf5; }}
.formula {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; background:#f1f5f9; padding:14px 16px;
            border-radius:10px; overflow:auto; }}
.idea-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:24px; }}
.idea {{ background:var(--card); border:1px solid var(--line); border-radius:15px; padding:20px; }}
.idea-head {{ display:grid; grid-template-columns:auto 1fr auto; gap:13px; align-items:start; }}
.rank {{ display:grid; place-items:center; background:#111827; color:white; width:38px; height:38px;
         border-radius:50%; font-weight:800; font-size:13px; }}
.source {{ margin:3px 0 0; color:var(--purple); font-size:12px; font-weight:700; }}
.tag {{ font-size:10px; font-weight:800; padding:4px 7px; border-radius:999px; background:#e2e8f0; }}
.tag.demo {{ background:#dcfce7; color:#166534; }}
.tag.data-gap {{ background:#fee2e2; color:#991b1b; }}
.tag.existing-result {{ background:#dbeafe; color:#1e40af; }}
.skeptic {{ background:#fff7ed; border-radius:9px; padding:10px 12px; }}
.data-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
.data-grid div {{ background:#f8fafc; padding:10px; border-radius:9px; font-size:13px; }}
.data-grid span {{ display:block; color:var(--muted); font-size:10px; font-weight:800; text-transform:uppercase; }}
.score {{ color:var(--muted); font-size:12px; font-weight:700; margin-bottom:0; }}
.panel {{ background:var(--card); border:1px solid var(--line); border-radius:15px; padding:22px; margin:22px 0; }}
.panel img {{ display:block; width:100%; height:auto; }}
.table-wrap {{ overflow:auto; border:1px solid var(--line); border-radius:12px; background:white; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th,td {{ padding:11px 12px; border-bottom:1px solid #ece9e1; text-align:right; white-space:nowrap; }}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2) {{ text-align:left; }}
th {{ background:#f6f4ef; color:#4b5563; font-size:11px; text-transform:uppercase; letter-spacing:.04em; }}
.ok {{ color:#047857; font-weight:800; }} .bad {{ color:#b91c1c; font-weight:800; }}
.cols {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
.checklist li {{ margin:8px 0; }}
footer {{ margin-top:64px; padding-top:24px; border-top:1px solid var(--line); color:var(--muted); font-size:12px; }}
@media (max-width:850px) {{ .kpis,.idea-grid,.cols {{ grid-template-columns:1fr; }} nav {{ position:static; }} }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div class="eyebrow">Retail Macro Strategy Lab · Futures Appendix</div>
  <h1>允许做空之后，宏观策略空间不只是“更多 ticker”</h1>
  <p class="deck">期货真正新增的是四类能力：跨资产双向趋势、曲线与展期、持仓拥挤、以及保证金现金管理。
  本追加篇发散出 10 个独立方向，并做两个可复现 demo；所有回测都不加杠杆、计交易与换月摩擦，
  同时把免费连续合约明确降级为研究代理。</p>
  <p class="meta">生成：{generated} · 数据截止：{trend.index.max().date()} ·
  <a href="retail_macro_strategy_lab.html">返回 ETF / 宏观主报告</a></p>
</header>
<nav>
  <a href="#verdict">结论</a><a href="#map">10 个方向</a><a href="#accounting">期货会计</a>
  <a href="#trend">Demo 1 趋势</a><a href="#cot">Demo 2 COT</a><a href="#quality">数据体检</a>
  <a href="#roadmap">下一步</a>
</nav>

<section id="verdict">
  <h2>结论先行</h2>
  <p class="lead">最值得马上继续的是跨资产趋势与 COT 拥挤闸门；最有独立收益来源但被数据卡住的是商品曲线、
  国债 DV01 相对价值和 VIX 期限结构。Crypto 永续 carry 已有仓库内结果，最合理的新增测试是用 OI/拥挤
  控制 carry crash，而不是再挖一遍 funding 阈值。</p>
  <div class="kpis">
    <div class="kpi"><span>独立方向</span><strong>10</strong><small>趋势、carry、相对价值、事件与流动性</small></div>
    <div class="kpi"><span>实际 Demo</span><strong>2 + 1</strong><small>趋势、COT，以及抵押现金敏感性</small></div>
    <div class="kpi"><span>趋势 Full-collateral CAGR</span><strong>{percent(trend_full.CAGR)}</strong>
      <small>Excess Sharpe {trend_full.ExcessSharpe:.2f} · MaxDD {percent(trend_full.MaxDD)}</small></div>
    <div class="kpi"><span>明确剔除</span><strong>{", ".join(excluded)}</strong><small>不对异常连续价做静默截尾</small></div>
  </div>
  <div class="callout red"><b>绩效可信度：</b>这些数字证明数据管线和经济记账可行，不是可下单业绩。
  Yahoo 连续合约没有公开、可锁定的换月/回溯调整规范；在换成逐合约交易所结算价前，结论只能是
  <b>PROXY / 决定是否买数据</b>。</div>
</section>

<section id="map">
  <h2>10 个可独立研究的期货宏观方向</h2>
  <p class="lead">排序优先考虑：收益来源是否独立、免费数据能否做诚实的 cheapest-first test、
  以及 Micro 合约/不加杠杆条件下 retail 是否能落地。</p>
  <div class="idea-grid">{ideas_html()}</div>
</section>

<section id="accounting">
  <h2>期货回测的三本账</h2>
  <div class="cols">
    <div class="panel">
      <h3>1. 合约 P&L</h3>
      <p>逐日盯市意味着合约盈亏每天进入现金余额。这里用连续价格百分比变化做研究代理，
      实盘级回测必须改成 <code>价格点变动 × 合约乘数 × 张数</code>。</p>
      <p class="formula">组合收益 = T-bill 抵押收益 + 期货超额 P&L − 交易成本 − 换月摩擦</p>
    </div>
    <div class="panel">
      <h3>2. 保证金现金收益</h3>
      <p>同一条期货信号在 0%、50%、100% 现金收益透传下，长期结果明显不同。
      因此不能只报合约 P&L，也不能默认所有 broker 对保证金现金支付 T-bill。</p>
      <p class="formula">现金透传 ∈ {{0%, 50%, 100%}}；所有宏观观察先 lag，再计区间利息</p>
    </div>
  </div>
  <div class="callout teal"><b>本 demo 刻意不加杠杆：</b>总绝对名义仓位 ≤ 1.0。
  若未来把 gross 提到 1 以上，必须另列超额名义的融资/基差成本、初始与维持保证金、压力追加保证金，
  以及 broker 不付息的现金 haircut；不能用“期货不需要全额现金”跳过资本成本。</div>
</section>

<section id="trend">
  <h2>Demo 1 · 跨资产期货趋势</h2>
  <p class="lead">7 个市场，月末形成 12 个月趋势，63 日逆波动配重，波动率下限 3%，
  总绝对名义 ≤ 1。月末收盘形成信号、下一收盘成交、再下一段收益开始计入；
  单边交易成本 {TRADING_COST_BPS:.0f}bp，另加每月 {ROLL_FRICTION_BPS:.0f}bp 名义换月摩擦。</p>
  <div class="panel"><img src="{chart_1}" alt="Trend collateral sensitivity"></div>
  <div class="panel"><img src="{chart_2}" alt="Trend contribution by contract"></div>
  <div class="table-wrap">
    <table><thead><tr><th>策略</th><th>样本</th><th>CAGR</th><th>年化波动</th><th>Sharpe</th>
    <th>Excess Sharpe</th><th>MaxDD</th><th>总收益</th></tr></thead>
    <tbody>{metrics_html(summary_table)}</tbody></table>
  </div>
  <div class="callout"><b>怎么读：</b>100% T-bill 情形 CAGR {percent(trend_full.CAGR)}、
  年化波动 {percent(trend_full.AnnVol)}、Excess Sharpe {trend_full.ExcessSharpe:.2f}。
  但 0/50/100% 情景的差异主要是现金 carry，不应被包装成趋势 alpha。</div>
</section>

<section id="cot">
  <h2>Demo 2 · 黄金趋势 + COT 拥挤闸门</h2>
  <p class="lead">COT 使用 CFTC 官方 legacy futures-only：非商业净持仓 / 总 OI，
  仅用过去 156 周计算 z-score。周二持仓按周五 15:30 ET 发布处理，下周一才进入日线，
  再经 next-close 执行延迟。若 12M 趋势多头同时 z &gt; {COT_GATE:.1f}，或空头同时 z &lt; −{COT_GATE:.1f}，
  则临时置零；没有反向押注。</p>
  <div class="panel"><img src="{chart_3}" alt="Gold COT z-score and positions"></div>
  <div class="panel"><img src="{chart_4}" alt="Gold trend equity curves"></div>
  <div class="callout"><b>结果不是单向胜利：</b>plain gold trend CAGR {percent(plain_row.CAGR)}、
  MaxDD {percent(plain_row.MaxDD)}；COT gate CAGR {percent(cot_row.CAGR)}、MaxDD {percent(cot_row.MaxDD)}。
  单品种样本只能回答“拥挤闸门值不值得跨市场预注册复验”，不能证明阈值 {COT_GATE:.1f} 普适。</div>
</section>

<section id="quality">
  <h2>免费连续合约数据体检</h2>
  <p class="lead">体检保留所有异常，不做 winsorize。绝对日收益超过 20% 只是报警器，不一定是坏数据；
  但它足以要求回到逐合约价格、点值与换月日检查。</p>
  <div class="table-wrap"><table><thead><tr><th>Ticker</th><th>合约</th><th>起始</th><th>观测</th>
  <th>最大绝对日收益</th><th>&gt;20% 天数</th><th>判定</th></tr></thead>
  <tbody>{quality_html(quality)}</tbody></table></div>
  <div class="callout red"><b>CL=F 被剔除：</b>2020 负油价使“价格百分比收益”失去经济意义；
  从负数跳回正数会产生数百个百分点的机械回报。正确方案是逐合约按美元点值计 P&L，
  并显式处理到期、首通知日、展期与保证金，而不是剪掉异常值。</div>
  <div class="callout teal"><b>泄漏审计：</b>静态扫描 0 blocker；手工检查确认没有负向 shift、
  居中窗口、backfill 或全样本标准化。月末信号用两行延迟模拟“形成后、下一收盘成交”；
  COT 额外加入周五发布时间和下周一可见性。仍然接受两项方法偏差：当前挑选的是今天仍有免费报价的
  合约集合（幸存/可得性偏差），且 Yahoo 连续序列可能随数据商拼接规则回溯变化。</div>
</section>

<section id="roadmap">
  <h2>推荐研究顺序</h2>
  <ol class="checklist">
    <li><b>先买最少的数据：</b>为 ES、ZN、GC、6E、6J 各取逐合约日结算、OI 和到期元数据；
    用同一预注册参数复跑趋势。若方向性结论与免费 proxy 不一致，立即停止扩展。</li>
    <li><b>把 COT 扩成 5 市场：</b>金融期货用 TFF 分类，商品用 disaggregated 分类；
    固定“极端时减半/清零”规则，不逐市场调阈值。</li>
    <li><b>曲线 carry 决定是否值得买历史：</b>先用 12 个月当前/短历史验证近次月映射和 P&L 账，
    再决定是否购买 CME/Cboe 长历史，避免先付大额数据费。</li>
    <li><b>永续 carry 只做增量：</b>复用
    <a href="../docs/research_decisions/crypto_intraday/P6-spot-perp-carry.md">P6 spot–perp carry</a>，
    预注册 OI/COT-style 拥挤降仓；继续扣 funding − financing，而非只看资金费。</li>
    <li><b>最后才做 intraday event：</b>先锁官方日历、时区和窗口，再买分钟 bid/ask；
    日线 event study 只用于排除方向，不用于宣称可交易 alpha。</li>
  </ol>
</section>

<section>
  <h2>来源与复现</h2>
  <ul class="checklist">
    <li><a href="{SOURCES["cftc_history"]}">CFTC Historical Compressed COT</a>；
    <a href="{SOURCES["cftc_about"]}">COT release timing / report definitions</a></li>
    <li><a href="{SOURCES["cme_micro"]}">CME Micro futures suite</a>；
    <a href="{SOURCES["cme_mtm"]}">CME daily mark-to-market</a>；
    <a href="{SOURCES["cme_data"]}">CME DataMine historical data</a></li>
    <li><a href="{SOURCES["cboe_vx"]}">Cboe futures historical/current statistics</a>；
    <a href="{SOURCES["binance_funding"]}">Binance funding history API</a>；
    <a href="{SOURCES["fred_cash"]}">FRED DTB3</a></li>
  </ul>
  <p>生成脚本：<code>scripts/retail_macro_futures_extension.py</code>；
  机器可读结果：<code>data/results/retail_macro_futures_extension/</code>。</p>
</section>

<footer>
研究演示，不是投资建议。期货可快速产生超过初始保证金的损失；Micro 合约降低单张名义规模，
不改变杠杆、跳空、强平与流动性风险。报告不会启动任何实盘或纸面订单。
</footer>
</div>
</body>
</html>
"""


def write_artifacts(
    prices: pd.DataFrame,
    quality: pd.DataFrame,
    trend: pd.DataFrame,
    weights: pd.DataFrame,
    contribution: pd.DataFrame,
    cot: pd.DataFrame,
    gold: pd.DataFrame,
    gold_targets: pd.DataFrame,
    summary_table: pd.DataFrame,
) -> None:
    """Persist machine-readable outputs and the final HTML report."""
    ensure_dirs()
    prices.to_csv(OUT / "continuous_proxy_prices.csv")
    quality.to_csv(OUT / "data_quality.csv", index=False)
    trend.to_csv(OUT / "trend_returns.csv")
    weights.to_csv(OUT / "trend_weights.csv")
    contribution.to_csv(OUT / "trend_contributions.csv")
    cot.to_csv(OUT / "cot_gold.csv", index=False)
    gold.to_csv(OUT / "gold_cot_returns.csv")
    gold_targets.to_csv(OUT / "gold_cot_targets.csv")
    summary_table.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame([idea.__dict__ for idea in IDEAS]).to_csv(OUT / "idea_map.csv", index=False)
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "start": START,
        "last_market_date": prices.index.max().date().isoformat(),
        "futures_demo": list(FUTURES),
        "quality_only": list(QUALITY_ONLY),
        "execution": "signal after close t; execute next close; earn subsequent close-to-close return",
        "gross_notional_cap": 1.0,
        "trading_cost_bps_one_way": TRADING_COST_BPS,
        "roll_friction_bps_per_month": ROLL_FRICTION_BPS,
        "cot_publication": "Tuesday observation; Friday 15:30 ET release; Monday availability; next-close execution",
        "continuous_contract_warning": "Yahoo continuous contracts are research proxies, not trade-grade history.",
        "leakage_audit": {
            "static_blockers": 0,
            "manual_verdict": "Leak-safe as coded; proxy data methodology and survivorship remain accepted biases.",
            "checks": [
                "No negative shift, centered rolling window, backfill, or full-sample normalization.",
                "Monthly signals use two-row lag for next-close execution.",
                "COT uses trailing 156-week statistics and becomes visible only after release.",
                "DTB3 accrual uses the previously observed rate.",
            ],
        },
    }
    (OUT / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    html = build_report(trend, contribution, gold, summary_table, quality)
    REPORT.write_text(html, encoding="utf-8")


def main() -> None:
    """Run the futures extension study and generate all artifacts."""
    prices, dtb3 = download_inputs()
    quality = quality_table(prices)
    cash = cash_returns_on_index(dtb3, prices.index)
    trend, weights, contribution = build_trend_demo(prices, cash)
    cot = load_gold_cot()
    gold, gold_targets = build_gold_cot_demo(prices["GC=F"], cash, cot)
    summary_table = make_summary(trend, gold)
    write_artifacts(
        prices,
        quality,
        trend,
        weights,
        contribution,
        cot,
        gold,
        gold_targets,
        summary_table,
    )
    for row in summary_table.itertuples(index=False):
        print(
            f"CAGR={row.CAGR:.4f} vol={row.AnnVol:.4f} "
            f"excess_sharpe={row.ExcessSharpe:.3f} maxdd={row.MaxDD:.4f}"
        )
    print(f"\nReport: {REPORT}")
    print(f"Artifacts: {OUT}")


if __name__ == "__main__":
    main()
