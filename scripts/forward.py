"""Monthly forward record: write down what the frozen rules decide, then score what was written earlier. Places no orders.

    python scripts/forward.py            # record the last finished month if it is missing, then refresh the report
    python scripts/forward.py --report   # only refresh the report

Writes experiments/forward/ledger.csv (append-only) and experiments/forward/README.md. Commit both: the commit time is the evidence.
"""

from __future__ import annotations

import argparse
import subprocess
import time

import numpy as np
import pandas as pd

from alpha_lab.backtest import forward as fw
from alpha_lab.data.loaders.fred import load_cash_rate
from alpha_lab.data.loaders.yfinance import load_prices
from alpha_lab.utils.paths import PROJECT_ROOT

FOLDER = PROJECT_ROOT / "experiments" / "forward"
LEDGER = FOLDER / "ledger.csv"
STATUS = {"benchmark": "基准", "calmer alternative": "较稳的备选", "rejected": "已否决", "comparison for combined": "combined 的对照"}


def load(now: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Adjusted closes and the T-bill rate, finished sessions only."""
    for wait in (10, 30, 0):                              # on a fresh machine Yahoo's local cache can be locked for a moment
        try:
            prices = load_prices(list(fw.ASSETS), "2006-01-01")
            break
        except ValueError:
            if not wait:
                raise
            time.sleep(wait)
    prices = prices[fw.closes(prices.index) + pd.Timedelta(hours=2) < now].dropna(subset=["SPY"])
    cash, source = load_cash_rate(prices.index)
    if not source.startswith("FRED"):
        raise RuntimeError("the T-bill rate is not available from FRED; try again later rather than record a guess")
    return prices, cash


def pct(x: float) -> str:
    return "–" if not np.isfinite(x) else f"{x:+.1%}"


def report(ledger: pd.DataFrame, prices: pd.DataFrame, cash: pd.Series) -> str:
    table = fw.summary(fw.forward_returns(ledger, prices, cash))
    base = table.loc["80/20", "return"]
    first = pd.to_datetime(ledger["recorded_at"], utc=True).min()
    lines = ["# 前瞻记录", "", "冻结的规则每月底写下目标仓位，之后再用真实价格计分。不下单，不用真钱。由 `scripts/forward.py` 生成，请勿手改。", "",
             f"- 首次记录：{first:%Y-%m-%d}", f"- 价格更新至：{prices.index[-1]:%Y-%m-%d}", f"- 已记录的决策月份：{ledger['asof'].nunique()} 个", "",
             "## 成绩（扣成本，相对现金）", "", "| 规则 | 研究结论 | 交易日 | 累计收益 | 比 80/20 | Sharpe | 最大回撤 |", "|---|---|---|---|---|---|---|"]
    for name, r in table.iterrows():
        ratio = "–" if not np.isfinite(r["sharpe"]) else f"{r['sharpe']:.2f}"
        gap = "–" if name == "80/20" else pct(r["return"] - base)
        lines.append(f"| {name} | {STATUS[fw.RULES[name].status]} | {r['days']:.0f} | {pct(r['return'])} | {gap} | {ratio} | {pct(r['drawdown'])} |")
    lines += ["", "不满一年不显示 Sharpe。几个月的成绩主要是运气：真实 Sharpe 为 0.5 的策略，平均也要约 16 年才能达到 t = 2。", "",
              f"## 最近一次决策（{ledger['asof'].max()} 收盘数据）", "", "| 规则 | 目标仓位 |", "|---|---|"]
    last = ledger[ledger["asof"] == ledger["asof"].max()]
    for name, rows in last.groupby("rule", sort=False):
        assets = rows[rows["asset"] != "CASH"].sort_values("weight", ascending=False)
        shown = ", ".join(f"{a} {w:.0%}" for a, w in zip(assets["asset"], assets["weight"], strict=True))
        lines.append(f"| {name} | {shown}; 现金 {rows.loc[rows['asset'] == 'CASH', 'weight'].iloc[0]:.0%} |")
    lines += ["", "仓位从记录之后的第一个收盘价开始计算，晚记录只会晚开始，不会倒填。现金为负表示借钱加仓；多空组合的现金来自卖空所得。", ""]
    return "\n".join(lines)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--report", action="store_true", help="only refresh the report")
    only_report = args.parse_args().report
    now = pd.Timestamp.now("UTC")
    prices, cash = load(now)
    if not only_report:
        code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        rows = fw.decide(prices, cash, now=now, code=code)
        print(f"{rows['asof'].iloc[0]}: {fw.append(LEDGER, rows)} new decisions recorded")
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "README.md").write_text(report(fw.read_ledger(LEDGER), prices, cash), encoding="utf-8", newline="\n")
    print(f"report: {FOLDER / 'README.md'}")


if __name__ == "__main__":
    main()
