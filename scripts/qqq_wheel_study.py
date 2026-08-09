"""Long-history synthetic QQQ wheel study and self-contained HTML report.

The reusable state machine lives in ``alpha_lab.backtest.wheel``.  This runner
downloads public QQQ/VXN/T-bill proxies, evaluates a prespecified parameter
grid, builds beta-matched QQQ+cash comparators, conditions results on regimes
and drawdowns, and renders a Chinese research report.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from alpha_lab.analytics.returns import drawdown  # noqa: E402
from alpha_lab.backtest.wheel import (  # noqa: E402
    WheelBacktestResult,
    WheelConfig,
    run_wheel_backtest,
)
from alpha_lab.data.loaders.fred import discount_rate_to_daily_rate, load_series  # noqa: E402

START = "1999-03-10"
END = None
PERIODS = 252
INITIAL_EQUITY = 1_000_000.0
OUT = ROOT / "data" / "results" / "qqq_wheel_strategy"
REPORT = ROOT / "reports" / "qqq_wheel_strategy_report.html"
OUT.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)

PUT_DELTAS = [0.10, 0.20, 0.30]
CALL_DELTAS = [0.15, 0.25, 0.35]
TENORS = [10, 21, 42]

ANCHORS = {
    "Defensive 10P/15C/21D": WheelConfig(
        put_target_delta=0.10,
        call_target_delta=0.15,
        tenor_trading_days=21,
        entry_spread_fraction=0.05,
    ),
    "Balanced 20P/25C/21D": WheelConfig(
        put_target_delta=0.20,
        call_target_delta=0.25,
        tenor_trading_days=21,
        entry_spread_fraction=0.05,
    ),
    "Premium 30P/35C/21D": WheelConfig(
        put_target_delta=0.30,
        call_target_delta=0.35,
        tenor_trading_days=21,
        entry_spread_fraction=0.05,
    ),
    "Balanced 20P/25C/42D": WheelConfig(
        put_target_delta=0.20,
        call_target_delta=0.25,
        tenor_trading_days=42,
        entry_spread_fraction=0.05,
    ),
}

COLORS = {
    "QQQ buy & hold": "#334155",
    "3M T-bill cash": "#2563eb",
    "Defensive 10P/15C/21D": "#7c3aed",
    "Balanced 20P/25C/21D": "#0f766e",
    "Premium 30P/35C/21D": "#ea580c",
    "Balanced 20P/25C/42D": "#0891b2",
    "Balanced beta-match": "#dc2626",
    "Balanced rolling beta-match": "#e11d48",
}


def download_market_data() -> tuple[pd.Series, pd.Series, pd.Series]:
    """Download QQQ total-return price, VXN, and the DTB3 discount rate."""
    cache = Path(tempfile.gettempdir()) / "alpha_lab_yf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache))
    raw = yf.download(
        ["QQQ", "^VXN"],
        start=START,
        end=END,
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=False,
        timeout=60,
    )
    if raw.empty:
        raise RuntimeError("yfinance returned no QQQ/VXN data")
    if not isinstance(raw.columns, pd.MultiIndex):
        raise RuntimeError("unexpected yfinance column layout")
    qqq = pd.to_numeric(raw["Adj Close"]["QQQ"], errors="coerce").rename("QQQ")
    vxn = (pd.to_numeric(raw["Close"]["^VXN"], errors="coerce") / 100.0).rename("VXN")
    last_complete_cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    last_market_date = min(
        pd.concat([qqq, vxn], axis=1).dropna().index.max(),
        last_complete_cutoff,
    )
    qqq = qqq.loc[:last_market_date]
    vxn = vxn.loc[:last_market_date]
    rates = load_series(
        "DTB3",
        start="2000-01-01",
        end=str((last_market_date + pd.Timedelta(days=1)).date()),
        timeout=60.0,
    )["DTB3"]
    return qqq, vxn, rates


def cash_inputs(
    discount_rate: pd.Series,
    index: pd.DatetimeIndex,
) -> tuple[pd.Series, pd.Series]:
    """Build prior-observation T-bill accrual and a lagged annual rate."""
    daily_rate = discount_rate_to_daily_rate(discount_rate).reindex(index).ffill().shift(1)
    annual_rate = (
        pd.to_numeric(discount_rate, errors="coerce").reindex(index).ffill().shift(1) / 100.0
    )
    day_gap = index.to_series().diff().dt.days.fillna(0.0)
    cash_return = ((1.0 + daily_rate) ** day_gap - 1.0).rename("cash_return")
    return annual_rate.rename("annual_rate"), cash_return


def prepare_market() -> pd.DataFrame:
    """Align the public proxies to the longest common, leak-safe history."""
    qqq, vxn, discount_rate = download_market_data()
    index = qqq.dropna().index
    annual_rate, cash_return = cash_inputs(discount_rate, index)
    frame = pd.concat([qqq, vxn, annual_rate, cash_return], axis=1).dropna()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame.to_parquet(OUT / "market_data.parquet")
    return frame


def cagr(returns: pd.Series) -> float:
    """Calendar-time CAGR from simple daily returns."""
    values = returns.dropna()
    if len(values) < 2:
        return float("nan")
    years = (values.index[-1] - values.index[0]).days / 365.25
    if years <= 0.0:
        return float("nan")
    return float((1.0 + values).prod() ** (1.0 / years) - 1.0)


def monthly_returns(returns: pd.Series) -> pd.Series:
    return ((1.0 + returns).resample("ME").prod() - 1.0).dropna()


def static_beta(
    strategy: pd.Series,
    qqq: pd.Series,
    cash: pd.Series,
) -> float:
    aligned = pd.concat(
        [strategy.rename("s"), qqq.rename("m"), cash.rename("c")], axis=1
    ).dropna()
    s_excess = aligned["s"] - aligned["c"]
    m_excess = aligned["m"] - aligned["c"]
    variance = float(m_excess.var(ddof=1))
    if variance <= 0.0:
        return float("nan")
    return float(s_excess.cov(m_excess) / variance)


def beta_matched_returns(
    strategy: pd.Series,
    qqq: pd.Series,
    cash: pd.Series,
) -> tuple[float, pd.Series]:
    beta = static_beta(strategy, qqq, cash)
    weight = float(np.clip(beta, 0.0, 1.0))
    matched = (weight * qqq + (1.0 - weight) * cash).rename("beta_match")
    return beta, matched


def rolling_beta_matched_returns(
    strategy: pd.Series,
    qqq: pd.Series,
    cash: pd.Series,
    *,
    window: int = 252,
    minimum: int = 126,
) -> tuple[pd.Series, pd.Series]:
    aligned = pd.concat(
        [strategy.rename("s"), qqq.rename("m"), cash.rename("c")], axis=1
    ).dropna()
    s_excess = aligned["s"] - aligned["c"]
    m_excess = aligned["m"] - aligned["c"]
    beta = (
        s_excess.rolling(window, min_periods=minimum).cov(m_excess)
        / m_excess.rolling(window, min_periods=minimum).var()
    ).shift(1)
    weight = beta.clip(0.0, 1.0)
    matched = (weight * aligned["m"] + (1.0 - weight) * aligned["c"]).rename(
        "rolling_beta_match"
    )
    return beta.rename("rolling_beta"), matched


def performance_row(
    returns: pd.Series,
    qqq: pd.Series,
    cash: pd.Series,
) -> dict[str, float]:
    aligned = pd.concat(
        [returns.rename("s"), qqq.rename("m"), cash.rename("c")], axis=1
    ).dropna()
    r = aligned["s"]
    excess = r - aligned["c"]
    market_excess = aligned["m"] - aligned["c"]
    beta = static_beta(r, aligned["m"], aligned["c"])
    alpha_daily = float((excess - beta * market_excess).mean())
    dd = drawdown(r)
    max_dd = float(dd.min())
    annual_vol = float(r.std(ddof=1) * np.sqrt(PERIODS))
    excess_sd = float(excess.std(ddof=1))
    downside = excess[excess < 0.0]
    months_s = monthly_returns(r)
    months_m = monthly_returns(aligned["m"])
    monthly = pd.concat([months_s.rename("s"), months_m.rename("m")], axis=1).dropna()
    up = monthly[monthly["m"] > 0.0]
    down = monthly[monthly["m"] < 0.0]
    ulcer = float(np.sqrt(np.mean(np.square(dd.clip(upper=0.0)))))
    var_5 = float(r.quantile(0.05))
    cvar_5 = float(r[r <= var_5].mean())
    total_cagr = cagr(r)
    cash_cagr = cagr(aligned["c"])
    _, matched = beta_matched_returns(r, aligned["m"], aligned["c"])
    return {
        "CAGR": total_cagr,
        "CashCAGR": cash_cagr,
        "ExcessCAGR": total_cagr - cash_cagr,
        "AnnVol": annual_vol,
        "CashSharpe": (
            float(excess.mean() / excess_sd * np.sqrt(PERIODS))
            if excess_sd > 0.0
            else float("nan")
        ),
        "Sortino": (
            float(excess.mean() / downside.std(ddof=1) * np.sqrt(PERIODS))
            if len(downside) > 1 and downside.std(ddof=1) > 0.0
            else float("nan")
        ),
        "MaxDD": max_dd,
        "Calmar": total_cagr / abs(max_dd) if max_dd < -1e-4 else float("nan"),
        "Ulcer": ulcer,
        "Beta": beta,
        "Correlation": float(r.corr(aligned["m"])),
        "JensenAlpha": alpha_daily * PERIODS,
        "BetaMatchCAGR": cagr(matched),
        "VsBetaMatch": total_cagr - cagr(matched),
        "UpCapture": (
            float(up["s"].mean() / up["m"].mean()) if len(up) and up["m"].mean() else np.nan
        ),
        "DownCapture": (
            float(down["s"].mean() / down["m"].mean())
            if len(down) and down["m"].mean()
            else np.nan
        ),
        "Skew": float(r.skew()),
        "DailyVaR5": var_5,
        "DailyCVaR5": cvar_5,
        "WorstDay": float(r.min()),
        "FinalWealth": float((1.0 + r).prod()),
    }


def run_one(frame: pd.DataFrame, config: WheelConfig) -> WheelBacktestResult:
    return run_wheel_backtest(
        frame["QQQ"],
        frame["VXN"],
        frame["cash_return"],
        frame["annual_rate"],
        config=config,
        initial_equity=INITIAL_EQUITY,
    )


def run_parameter_grid(
    frame: pd.DataFrame,
    qqq_returns: pd.Series,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    rows: list[dict[str, float | int | str]] = []
    returns: dict[str, pd.Series] = {}
    for put_delta, call_delta, tenor in product(PUT_DELTAS, CALL_DELTAS, TENORS):
        config = WheelConfig(
            put_target_delta=put_delta,
            call_target_delta=call_delta,
            tenor_trading_days=tenor,
            entry_spread_fraction=0.05,
        )
        result = run_one(frame, config)
        key = f"P{int(put_delta * 100):02d}_C{int(call_delta * 100):02d}_D{tenor}"
        returns[key] = result.returns
        stats = performance_row(result.returns, qqq_returns, frame["cash_return"])
        counts = result.events["event"].value_counts() if not result.events.empty else pd.Series()
        rows.append(
            {
                "Strategy": key,
                "PutDelta": put_delta,
                "CallDelta": call_delta,
                "DTE": tenor,
                **stats,
                "PutEntries": int(counts.get("put_entry", 0)),
                "PutAssignments": int(counts.get("put_assignment", 0)),
                "CallEntries": int(counts.get("call_entry", 0)),
                "CallAssignments": int(counts.get("call_assignment", 0)),
                "StockTime": float(result.state.isin(["stock", "covered_call"]).mean()),
                "MeanDeltaExposure": float(result.delta_exposure.mean()),
            }
        )
    table = pd.DataFrame(rows).sort_values(["DTE", "PutDelta", "CallDelta"])
    table.to_csv(OUT / "parameter_grid.csv", index=False)
    return table, returns


def run_sensitivity(
    frame: pd.DataFrame,
    qqq_returns: pd.Series,
) -> pd.DataFrame:
    base = ANCHORS["Balanced 20P/25C/21D"]
    rows: list[dict[str, float | str]] = []
    for iv_multiplier, spread, collateral in product(
        [0.90, 1.00, 1.10], [0.025, 0.05, 0.10], [0.50, 0.75, 1.00]
    ):
        config = replace(
            base,
            put_iv_multiplier=iv_multiplier,
            call_iv_multiplier=iv_multiplier,
            entry_spread_fraction=spread,
            collateral_fraction=collateral,
        )
        result = run_one(frame, config)
        stats = performance_row(result.returns, qqq_returns, frame["cash_return"])
        rows.append(
            {
                "IVMultiplier": iv_multiplier,
                "BidHaircut": spread,
                "Collateral": collateral,
                **stats,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "model_sensitivity.csv", index=False)
    return table


def drawdown_episodes(returns: pd.Series) -> pd.DataFrame:
    """Return completed and open peak-to-recovery drawdown episodes."""
    r = returns.dropna()
    wealth = (1.0 + r).cumprod()
    high = wealth.cummax().clip(lower=1.0)
    dd = wealth / high - 1.0
    rows: list[dict[str, object]] = []
    start: int | None = None
    for i, value in enumerate(dd.to_numpy()):
        underwater = value < -1e-12
        if underwater and start is None:
            start = i
        at_end = i == len(dd) - 1
        if start is not None and (not underwater or at_end):
            stop = i if not underwater else i + 1
            window = dd.iloc[start:stop]
            trough_date = window.idxmin()
            peak_pos = max(start - 1, 0)
            recovery_date = dd.index[i] if not underwater else pd.NaT
            rows.append(
                {
                    "Peak": dd.index[peak_pos],
                    "Trough": trough_date,
                    "Recovery": recovery_date,
                    "Depth": float(window.min()),
                    "UnderwaterDays": int(stop - start),
                    "TroughToRecoveryDays": (
                        int(i - dd.index.get_loc(trough_date)) if not underwater else np.nan
                    ),
                    "Recovered": not underwater,
                }
            )
            start = None
    return pd.DataFrame(rows).sort_values("Depth") if rows else pd.DataFrame()


def regime_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Build prior-day observable trend, volatility, and rate regimes."""
    signal_price = frame["QQQ"].shift(1)
    signal_ma = frame["QQQ"].rolling(200, min_periods=200).mean().shift(1)
    trend = pd.Series(
        np.where(signal_price >= signal_ma, "Uptrend", "Downtrend"),
        index=frame.index,
        dtype=object,
    )
    trend[signal_ma.isna()] = np.nan
    signal_vxn = frame["VXN"].shift(1)
    vol = pd.cut(
        signal_vxn,
        [-np.inf, 0.20, 0.30, np.inf],
        labels=["VXN <20", "VXN 20-30", "VXN >=30"],
        right=False,
    ).astype(object)
    rate = pd.cut(
        frame["annual_rate"],
        [-np.inf, 0.02, 0.04, np.inf],
        labels=["T-bill <2%", "T-bill 2-4%", "T-bill >=4%"],
        right=False,
    ).astype(object)
    combined = trend.astype(str) + " / " + pd.Series(vol, index=frame.index).astype(str)
    combined[trend.isna() | pd.Series(vol, index=frame.index).isna()] = np.nan
    return pd.DataFrame({"Trend": trend, "Volatility": vol, "Rate": rate, "Combined": combined})


def conditional_table(
    returns: dict[str, pd.Series],
    cash: pd.Series,
    labels: pd.Series,
    dimension: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for regime in labels.dropna().unique():
        mask = labels == regime
        for name, series in returns.items():
            aligned = pd.concat(
                [series.rename("r"), cash.rename("cash"), mask.rename("mask")], axis=1
            ).dropna()
            sample = aligned.loc[aligned["mask"].astype(bool)]
            if len(sample) < 20:
                continue
            excess = sample["r"] - sample["cash"]
            rows.append(
                {
                    "Dimension": dimension,
                    "Regime": str(regime),
                    "Strategy": name,
                    "Days": len(sample),
                    "AnnReturn": float(sample["r"].mean() * PERIODS),
                    "AnnVol": float(sample["r"].std(ddof=1) * np.sqrt(PERIODS)),
                    "ExcessSharpe": (
                        float(excess.mean() / excess.std(ddof=1) * np.sqrt(PERIODS))
                        if excess.std(ddof=1) > 0.0
                        else np.nan
                    ),
                    "WorstDay": float(sample["r"].min()),
                }
            )
    return pd.DataFrame(rows)


def period_table(
    returns: dict[str, pd.Series],
    qqq: pd.Series,
    cash: pd.Series,
) -> pd.DataFrame:
    periods = {
        "2001-2002 dot-com aftermath": ("2001-01-01", "2002-12-31"),
        "2003-2006 recovery": ("2003-01-01", "2006-12-31"),
        "2007-2009 GFC": ("2007-01-01", "2009-12-31"),
        "2010-2019 long expansion": ("2010-01-01", "2019-12-31"),
        "2020 pandemic": ("2020-01-01", "2020-12-31"),
        "2021 post-shock bull": ("2021-01-01", "2021-12-31"),
        "2022 tightening bear": ("2022-01-01", "2022-12-31"),
        "2023-present": ("2023-01-01", str(qqq.index.max().date())),
    }
    rows: list[dict[str, object]] = []
    for period, (start, end) in periods.items():
        for name, series in returns.items():
            sample = series.loc[start:end]
            if len(sample) < 20:
                continue
            stats = performance_row(sample, qqq.loc[start:end], cash.loc[start:end])
            rows.append({"Period": period, "Strategy": name, **stats})
    return pd.DataFrame(rows)


def block_bootstrap_mean_ci(
    returns: pd.Series,
    *,
    block: int = 21,
    draws: int = 2_000,
    seed: int = 20260721,
) -> tuple[float, float, float]:
    values = returns.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    starts = np.arange(max(len(values) - block + 1, 1))
    estimates = np.empty(draws)
    blocks_needed = int(np.ceil(len(values) / block))
    for i in range(draws):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        sample = np.concatenate([values[j : j + block] for j in chosen])[: len(values)]
        estimates[i] = sample.mean() * PERIODS
    point = float(values.mean() * PERIODS)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return point, float(low), float(high)


def fig_to_uri(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def plot_wealth(returns: dict[str, pd.Series]) -> str:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for name, r in returns.items():
        wealth = (1.0 + r.fillna(0.0)).cumprod()
        ax.plot(wealth.index, wealth, label=name, color=COLORS.get(name), linewidth=1.6)
    ax.set_yscale("log")
    ax.set_title("Growth of $1 (log scale)")
    ax.set_ylabel("Wealth")
    ax.grid(alpha=0.22)
    ax.legend(ncol=2, fontsize=8)
    return fig_to_uri(fig)


def plot_drawdowns(returns: dict[str, pd.Series]) -> str:
    fig, ax = plt.subplots(figsize=(11, 4.7))
    for name, r in returns.items():
        ax.plot(drawdown(r).index, drawdown(r), label=name, color=COLORS.get(name), linewidth=1.4)
    ax.axhline(0.0, color="#94a3b8", linewidth=0.8)
    ax.set_title("Drawdown from prior high")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(lambda x, _pos: f"{x:.0%}")
    ax.grid(alpha=0.22)
    ax.legend(ncol=2, fontsize=8)
    return fig_to_uri(fig)


def plot_parameter_surface(grid: pd.DataFrame) -> str:
    subset = grid[grid["DTE"] == 21]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    specs = [("CAGR", "CAGR", "RdYlGn"), ("MaxDD", "Max drawdown", "RdYlGn"), ("VsBetaMatch", "CAGR vs beta-match", "RdYlGn")]
    for ax, (column, title, cmap) in zip(axes, specs, strict=True):
        matrix = subset.pivot(index="PutDelta", columns="CallDelta", values=column)
        image = ax.imshow(matrix.to_numpy(), cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(matrix.columns)), [f"{x:.0%}" for x in matrix.columns])
        ax.set_yticks(range(len(matrix.index)), [f"{x:.0%}" for x in matrix.index])
        ax.set_xlabel("Call delta")
        ax.set_ylabel("Put delta")
        ax.set_title(title + " (21D)")
        for i in range(len(matrix.index)):
            for j in range(len(matrix.columns)):
                ax.text(j, i, f"{matrix.iloc[i, j]:.1%}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.75)
    fig.tight_layout()
    return fig_to_uri(fig)


def plot_frontier(grid: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for tenor, group in grid.groupby("DTE"):
        ax.scatter(-group["MaxDD"], group["CAGR"], label=f"{tenor}D", alpha=0.75, s=55)
    center = grid[(grid["PutDelta"] == 0.20) & (grid["CallDelta"] == 0.25)]
    for _, row in center.iterrows():
        ax.annotate(f"{int(row['DTE'])}D balanced", (-row["MaxDD"], row["CAGR"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.xaxis.set_major_formatter(lambda x, _pos: f"{x:.0%}")
    ax.yaxis.set_major_formatter(lambda x, _pos: f"{x:.0%}")
    ax.set_xlabel("Maximum drawdown (absolute)")
    ax.set_ylabel("CAGR")
    ax.set_title("Parameter cloud: return versus drawdown")
    ax.grid(alpha=0.22)
    ax.legend(title="Tenor")
    return fig_to_uri(fig)


def plot_beta_and_exposure(
    rolling_beta: pd.Series,
    delta_exposure: pd.Series,
) -> str:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(rolling_beta.index, rolling_beta, color="#dc2626", label="Rolling 252D beta")
    ax.plot(
        delta_exposure.rolling(63, min_periods=20).mean().index,
        delta_exposure.rolling(63, min_periods=20).mean(),
        color="#0f766e",
        alpha=0.9,
        label="63D mean model delta exposure",
    )
    ax.axhline(1.0, color="#94a3b8", linewidth=0.8, linestyle="--")
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("Balanced wheel: observed beta and model delta exposure")
    ax.grid(alpha=0.22)
    ax.legend()
    return fig_to_uri(fig)


def plot_regimes(table: pd.DataFrame) -> str:
    subset = table[
        (table["Dimension"] == "Combined")
        & table["Strategy"].isin(["QQQ buy & hold", "Balanced 20P/25C/21D"])
    ]
    pivot = subset.pivot(index="Regime", columns="Strategy", values="AnnReturn")
    order = [
        "Uptrend / VXN <20",
        "Uptrend / VXN 20-30",
        "Uptrend / VXN >=30",
        "Downtrend / VXN <20",
        "Downtrend / VXN 20-30",
        "Downtrend / VXN >=30",
    ]
    pivot = pivot.reindex([x for x in order if x in pivot.index])
    ax = pivot.plot(
        kind="bar",
        figsize=(10.5, 4.8),
        color=[COLORS.get(col, "#64748b") for col in pivot.columns],
    )
    ax.axhline(0.0, color="#334155", linewidth=0.8)
    ax.set_title("Conditional annualized mean return (prior-day regime)")
    ax.set_ylabel("Annualized mean")
    ax.yaxis.set_major_formatter(lambda x, _pos: f"{x:.0%}")
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(fontsize=8)
    return fig_to_uri(ax.figure)


def pct(value: object, digits: int = 1) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}%}"


def num(value: object, digits: int = 2) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def date_text(value: object) -> str:
    if pd.isna(value):
        return "未恢复"
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def dataframe_html(
    frame: pd.DataFrame,
    *,
    pct_cols: set[str] | None = None,
    num_cols: set[str] | None = None,
    date_cols: set[str] | None = None,
    index: bool = False,
) -> str:
    pct_cols = pct_cols or set()
    num_cols = num_cols or set()
    date_cols = date_cols or set()
    formatters: dict[str, object] = {}
    for column in frame.columns:
        if column in pct_cols:
            formatters[column] = pct
        elif column in num_cols:
            formatters[column] = num
        elif column in date_cols:
            formatters[column] = date_text
    return frame.to_html(index=index, border=0, escape=True, formatters=formatters)


def render_report(
    frame: pd.DataFrame,
    grid: pd.DataFrame,
    sensitivity: pd.DataFrame,
    anchor_results: dict[str, WheelBacktestResult],
    returns: dict[str, pd.Series],
    benchmark_metrics: pd.DataFrame,
    period_metrics: pd.DataFrame,
    regime_metrics: pd.DataFrame,
    beta: float,
    beta_match: pd.Series,
    rolling_beta: pd.Series,
    rolling_match: pd.Series,
    bootstrap: tuple[float, float, float],
) -> str:
    balanced = anchor_results["Balanced 20P/25C/21D"]
    balanced_stats = benchmark_metrics.loc["Balanced 20P/25C/21D"]
    qqq_stats = benchmark_metrics.loc["QQQ buy & hold"]
    cash_stats = benchmark_metrics.loc["3M T-bill cash"]
    beta_stats = performance_row(beta_match, returns["QQQ buy & hold"], returns["3M T-bill cash"])
    rolling_sample = pd.concat(
        [balanced.returns.rename("wheel"), rolling_match.rename("match")], axis=1
    ).dropna()
    rolling_gap = cagr(rolling_sample["wheel"]) - cagr(rolling_sample["match"])

    headline = benchmark_metrics.reset_index(names="Strategy")[[
        "Strategy", "CAGR", "AnnVol", "CashSharpe", "MaxDD", "Calmar", "Beta", "VsBetaMatch", "WorstDay"
    ]]
    headline = pd.concat(
        [
            headline,
            pd.DataFrame(
                [
                    {
                        "Strategy": f"Static beta-match ({np.clip(beta, 0, 1):.2f} QQQ + cash)",
                        **{key: beta_stats.get(key, np.nan) for key in headline.columns if key != "Strategy"},
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    state_share = balanced.state.value_counts(normalize=True).rename_axis("State").reset_index(name="TimeShare")
    event_counts = balanced.events["event"].value_counts().rename_axis("Event").reset_index(name="Count")
    assignment_rate = (
        event_counts.set_index("Event").get("Count", pd.Series(dtype=float)).get("put_assignment", 0)
        / max(event_counts.set_index("Event").get("Count", pd.Series(dtype=float)).get("put_entry", 1), 1)
    )

    tenor_summary = grid.groupby("DTE").agg(
        MedianCAGR=("CAGR", "median"),
        MinCAGR=("CAGR", "min"),
        MaxCAGR=("CAGR", "max"),
        MedianMaxDD=("MaxDD", "median"),
        MedianBeta=("Beta", "median"),
        MedianVsBeta=("VsBetaMatch", "median"),
    ).reset_index()
    top_calmar = grid.sort_values(["Calmar", "CAGR"], ascending=False).head(8)[[
        "Strategy", "PutDelta", "CallDelta", "DTE", "CAGR", "MaxDD", "Calmar", "Beta", "VsBetaMatch", "StockTime"
    ]]
    bottom_vs_beta = grid.sort_values("VsBetaMatch").head(8)[[
        "Strategy", "CAGR", "MaxDD", "Beta", "BetaMatchCAGR", "VsBetaMatch"
    ]]
    robustness_summary = sensitivity.groupby(["IVMultiplier", "Collateral"]).agg(
        MinCAGR=("CAGR", "min"),
        MaxCAGR=("CAGR", "max"),
        WorstMaxDD=("MaxDD", "min"),
        MinVsBeta=("VsBetaMatch", "min"),
        MaxVsBeta=("VsBetaMatch", "max"),
    ).reset_index()

    combined_regime = regime_metrics[
        (regime_metrics["Dimension"] == "Combined")
        & regime_metrics["Strategy"].isin(["QQQ buy & hold", "Balanced 20P/25C/21D"])
    ][["Regime", "Strategy", "Days", "AnnReturn", "AnnVol", "ExcessSharpe", "WorstDay"]]
    rate_regime = regime_metrics[
        (regime_metrics["Dimension"] == "Rate")
        & regime_metrics["Strategy"].isin(["QQQ buy & hold", "Balanced 20P/25C/21D"])
    ][["Regime", "Strategy", "Days", "AnnReturn", "AnnVol", "ExcessSharpe", "WorstDay"]]
    selected_periods = period_metrics[
        period_metrics["Strategy"].isin(
            ["QQQ buy & hold", "Balanced 20P/25C/21D", "Balanced beta-match"]
        )
    ][["Period", "Strategy", "CAGR", "AnnVol", "MaxDD", "Beta", "VsBetaMatch"]]

    qqq_episodes = drawdown_episodes(returns["QQQ buy & hold"]).head(8)
    episode_rows: list[dict[str, object]] = []
    for _, episode in qqq_episodes.iterrows():
        start = pd.Timestamp(episode["Peak"])
        end = pd.Timestamp(episode["Recovery"]) if pd.notna(episode["Recovery"]) else frame.index.max()
        for name in ["QQQ buy & hold", "Balanced 20P/25C/21D", "Balanced beta-match"]:
            sample = returns[name].loc[start:end]
            episode_rows.append(
                {
                    "QQQPeak": start,
                    "QQQTrough": episode["Trough"],
                    "QQQRecovery": episode["Recovery"],
                    "Strategy": name,
                    "WindowReturn": float((1.0 + sample).prod() - 1.0),
                    "WindowMaxDD": float(drawdown(sample).min()),
                }
            )
    episode_table = pd.DataFrame(episode_rows)

    wealth_chart = plot_wealth({
        name: returns[name]
        for name in [
            "QQQ buy & hold",
            "3M T-bill cash",
            "Defensive 10P/15C/21D",
            "Balanced 20P/25C/21D",
            "Premium 30P/35C/21D",
            "Balanced beta-match",
        ]
    })
    dd_chart = plot_drawdowns({
        name: returns[name]
        for name in [
            "QQQ buy & hold",
            "Defensive 10P/15C/21D",
            "Balanced 20P/25C/21D",
            "Premium 30P/35C/21D",
            "Balanced beta-match",
        ]
    })
    surface_chart = plot_parameter_surface(grid)
    frontier_chart = plot_frontier(grid)
    beta_chart = plot_beta_and_exposure(rolling_beta, balanced.delta_exposure)
    regime_chart = plot_regimes(regime_metrics)

    start = frame.index.min().strftime("%Y-%m-%d")
    end = frame.index.max().strftime("%Y-%m-%d")
    years = (frame.index.max() - frame.index.min()).days / 365.25
    boot_point, boot_low, boot_high = bootstrap
    verdict_class = "warn" if balanced_stats["VsBetaMatch"] <= 0 else "verdict"
    verdict_text = (
        "核心 balanced wheel 在全样本没有胜过同 beta 的 QQQ+国债现金；期权收入主要是把一部分上涨空间换成现金流与较浅回撤。"
        if balanced_stats["VsBetaMatch"] <= 0
        else "核心 balanced wheel 在全样本略胜同 beta 的 QQQ+国债现金，但模型与参数不确定性仍不足以证明可执行 alpha。"
    )

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QQQ Wheel Strategy 长历史参数、Regime 与回撤研究</title>
<style>
:root{{--ink:#172033;--muted:#64748b;--line:#dbe3ee;--panel:#f8fafc;--teal:#0f766e;--blue:#2563eb;--orange:#ea580c;--red:#dc2626}}
*{{box-sizing:border-box}} body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans SC","Microsoft YaHei",Arial,sans-serif;max-width:1180px;margin:0 auto;padding:30px 24px;color:var(--ink);line-height:1.62;background:white}}
h1{{font-size:30px;line-height:1.2;margin:0 0 6px}} h2{{font-size:21px;margin:38px 0 13px;padding-bottom:7px;border-bottom:2px solid var(--line)}} h3{{font-size:16px;margin:22px 0 8px}}
.sub{{color:var(--muted);font-size:13px}} .kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:18px 0}} .kpi{{border:1px solid var(--line);border-radius:10px;padding:13px 14px;background:var(--panel)}} .kpi .v{{font-size:23px;font-weight:750;color:var(--teal)}} .kpi .l{{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
.verdict,.warn,.danger,.note{{padding:13px 15px;border-radius:7px;margin:15px 0}} .verdict{{background:#ecfdf5;border-left:5px solid var(--teal)}} .warn{{background:#fff7ed;border-left:5px solid var(--orange)}} .danger{{background:#fef2f2;border-left:5px solid var(--red)}} .note{{background:#eff6ff;border-left:5px solid var(--blue)}}
table{{border-collapse:collapse;width:100%;font-size:12.2px;margin:9px 0;display:block;overflow-x:auto}} th,td{{border:1px solid var(--line);padding:6px 8px;text-align:right;white-space:nowrap}} th{{background:#f1f5f9}} th:first-child,td:first-child{{text-align:left}}
img{{width:100%;border:1px solid #edf2f7;border-radius:9px;margin:9px 0}} .grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(410px,1fr));gap:16px}} code{{background:#f1f5f9;padding:1px 5px;border-radius:4px}} li{{margin:5px 0}} a{{color:#1d4ed8}} .small{{font-size:12px;color:var(--muted)}} .toc a{{text-decoration:none}} .pill{{display:inline-block;border-radius:999px;background:#e2e8f0;padding:2px 8px;font-size:11px;margin-right:5px}}
@media(max-width:650px){{body{{padding:20px 12px}} h1{{font-size:25px}} .grid2{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>QQQ Wheel Strategy：长历史、参数、Regime 与回撤</h1>
<div class="sub">研究区间 {start} 至 {end}（{years:.1f} 年） · daily marked-to-model · 27 个主参数组合 · 国债现金收益已计入 · 生成日期 {pd.Timestamp.now().strftime('%Y-%m-%d')}</div>

<div class="{verdict_class}"><b>结论先行：</b>{verdict_text}<br>
这是一份<b>合成期权回测</b>，不是历史期权链逐笔回放。可信用途是理解风险暴露、参数方向和 regime 行为；不能把精确 CAGR 当成可成交业绩。</div>

<div class="kpis">
 <div class="kpi"><div class="v">{pct(balanced_stats['CAGR'])}</div><div class="l">Balanced CAGR</div></div>
 <div class="kpi"><div class="v">{pct(balanced_stats['MaxDD'])}</div><div class="l">Balanced max drawdown</div></div>
 <div class="kpi"><div class="v">{balanced_stats['Beta']:.2f}</div><div class="l">QQQ beta</div></div>
 <div class="kpi"><div class="v">{pct(balanced_stats['VsBetaMatch'])}</div><div class="l">CAGR vs beta match</div></div>
 <div class="kpi"><div class="v">{pct(qqq_stats['CAGR'])}</div><div class="l">QQQ CAGR</div></div>
 <div class="kpi"><div class="v">{pct(cash_stats['CAGR'])}</div><div class="l">T-bill CAGR</div></div>
</div>

<div class="toc note"><b>报告导航：</b>
<a href="#method">方法与边界</a> · <a href="#headline">总览</a> · <a href="#beta">Beta 公平比较</a> · <a href="#params">参数</a> · <a href="#regime">Regime</a> · <a href="#dd">回撤</a> · <a href="#robust">稳健性</a> · <a href="#audit">审计与结论</a></div>

<h2 id="method">1 · 问题、方法与模型边界</h2>
<p><b>研究问题：</b>持续卖 cash-secured QQQ put，被指派后持有 QQQ 并持续卖 covered call，是否能在尽量长的历史里改善风险调整后收益？若只承担了较低 QQQ beta，是否胜过“同 beta 的 QQQ + 剩余资金赚 3M Treasury yield”？</p>
<p><b>机制：</b>wheel 同时收取短波动/偏度风险溢价、牺牲部分上行，并在 put 指派后承担路径依赖的 QQQ beta。它不是“固定收益增强”；危机中 put delta 会快速接近 1，而反弹中 covered call 又可能锁住卖出价。</p>
<div class="danger"><b>最重要限制：</b>免费数据没有 25 年可执行 QQQ option chain。本报告用 VXN 作为 30 天 Nasdaq-100 implied-vol proxy，以 Black-Scholes 每日估值，并对卖出价作 mid 的 5% haircut、每合约 $0.65 commission。模型忽略 American-style early assignment、离散股息、真实 skew/term structure、pin risk、税务、保证金与流动性冲击。因此精确收益可能明显偏差。</div>
<ul>
 <li><b>数据：</b>QQQ adjusted close、VXN、FRED DTB3。VXN 有效起点决定主样本起点；现金按上一可用 DTB3 观察值跨日复利。</li>
 <li><b>执行：</b>昨日收盘确定 delta strike，今日收盘按模型 bid 成交；当日没有成交前 P&amp;L。到期日先结算，下一交易日才开新腿。</li>
 <li><b>合约：</b>为消除账户规模造成的整数合约噪声，允许 fractional contract equivalents；报告用 $1m 初始 NAV，commission 按合约等比例计。</li>
 <li><b>基线参数：</b>20-delta put / 25-delta call / 21 trading-day tenor / 100% CSP collateral / 100% assigned shares covered。</li>
 <li><b>多重检验：</b>27 格参数只作形状与敏感性描述，没有从全样本“挑赢家”作为推荐，也没有独立 sealed holdout。</li>
</ul>

<h2 id="headline">2 · 全样本表现总览</h2>
{dataframe_html(headline, pct_cols={'CAGR','AnnVol','MaxDD','VsBetaMatch','WorstDay'}, num_cols={'CashSharpe','Calmar','Beta'})}
<p class="small">CashSharpe 使用每日策略收益减当日 T-bill 收益；VsBetaMatch 是策略 CAGR 减去其自身静态 beta-matched QQQ+cash CAGR。QQQ 自身的 VsBetaMatch 机械地接近 0。</p>
<img src="{wealth_chart}" alt="wealth chart">
<div class="note"><b>如何读：</b>wheel 的曲线更平并不自动代表 alpha。它天然比 QQQ 少承担 beta、卖掉右尾；真正公平的判据是同 beta 的 QQQ+cash 和 Jensen alpha，而不是只看 Sharpe 或最大回撤。</div>

<h3>Balanced 策略实际处于什么状态</h3>
<div class="grid2"><div>{dataframe_html(state_share, pct_cols={'TimeShare'})}</div><div>{dataframe_html(event_counts)}</div></div>
<p>Put 到期指派率约 <b>{assignment_rate:.1%}</b>。平均模型 delta exposure 为 <b>{balanced.delta_exposure.mean():.2f}</b>，但危机期间会明显抬升；单一“平均 beta”会掩盖这一非线性。</p>

<h2 id="beta">3 · 与 beta-matched QQQ + Treasury cash 的公平比较</h2>
<p>静态比较先用全样本回归 beta <b>{beta:.3f}</b>，再构造 <b>{np.clip(beta,0,1):.1%} QQQ + {1-np.clip(beta,0,1):.1%} T-bill cash</b>。这是事后风险归因，不是可提前知道权重的交易策略。为降低这个缺陷，另做了 252 日滚动 beta、至少 126 日样本、滞后 1 天的 ex-ante comparator。</p>
<div class="kpis">
 <div class="kpi"><div class="v">{pct(balanced_stats['BetaMatchCAGR'])}</div><div class="l">Static beta-match CAGR</div></div>
 <div class="kpi"><div class="v">{pct(balanced_stats['VsBetaMatch'])}</div><div class="l">Wheel minus static match</div></div>
 <div class="kpi"><div class="v">{pct(balanced_stats['JensenAlpha'])}</div><div class="l">Annual Jensen alpha</div></div>
 <div class="kpi"><div class="v">{pct(rolling_gap)}</div><div class="l">Wheel minus lagged rolling match</div></div>
 <div class="kpi"><div class="v">{pct(balanced_stats['UpCapture'])}</div><div class="l">Monthly up capture</div></div>
 <div class="kpi"><div class="v">{pct(balanced_stats['DownCapture'])}</div><div class="l">Monthly down capture</div></div>
</div>
<img src="{beta_chart}" alt="beta chart">
<div class="warn"><b>核心判断：</b>若 VsBetaMatch 与 JensenAlpha 接近或低于 0，wheel 的较小回撤主要来自较低/时变 beta，而不是免费 option alpha。若它们为正，也仍须通过真实 chain、早行权和税费验证。</div>

<h2 id="params">4 · 参数面：delta、tenor 与风险/收益</h2>
<p><span class="pill">Put Δ 10/20/30</span><span class="pill">Call Δ 15/25/35</span><span class="pill">Tenor 10/21/42 trading days</span> 共 27 个预设组合。Put delta 越高通常 premium 与指派概率越高；Call delta 越高通常 strike 越低、premium 越高但上行封顶更强；短 tenor 换仓与成本更频繁。</p>
<img src="{surface_chart}" alt="parameter heatmap">
<img src="{frontier_chart}" alt="parameter frontier">
<h3>按 tenor 汇总（每个 tenor 的 9 个 delta 组合）</h3>
{dataframe_html(tenor_summary, pct_cols={'MedianCAGR','MinCAGR','MaxCAGR','MedianMaxDD','MedianVsBeta'}, num_cols={'MedianBeta'})}
<h3>最高 Calmar 的 8 个格子（仅描述，不是推荐）</h3>
{dataframe_html(top_calmar, pct_cols={'PutDelta','CallDelta','CAGR','MaxDD','VsBetaMatch','StockTime'}, num_cols={'Calmar','Beta'})}
<h3>相对 beta-match 最弱的 8 个格子</h3>
{dataframe_html(bottom_vs_beta, pct_cols={'CAGR','MaxDD','BetaMatchCAGR','VsBetaMatch'}, num_cols={'Beta'})}
<p class="small">完整 27 格结果随报告保存为 <code>data/results/qqq_wheel_strategy/parameter_grid.csv</code>。</p>

<h2 id="regime">5 · 不同 Regime 的表现</h2>
<p>Regime 标签只用前一交易日已知信息：QQQ 相对其 200 日均线，VXN 固定分桶（&lt;20、20–30、≥30），以及上一可用 3M T-bill yield。条件年化收益是“该类交易日平均收益 × 252”，不是可连续投资的 CAGR。</p>
<img src="{regime_chart}" alt="regime chart">
<h3>趋势 × VXN regime</h3>
{dataframe_html(combined_regime, pct_cols={'AnnReturn','AnnVol','WorstDay'}, num_cols={'ExcessSharpe'})}
<h3>短利率 regime</h3>
{dataframe_html(rate_regime, pct_cols={'AnnReturn','AnnVol','WorstDay'}, num_cols={'ExcessSharpe'})}
<h3>主要历史阶段</h3>
{dataframe_html(selected_periods, pct_cols={'CAGR','AnnVol','MaxDD','VsBetaMatch'}, num_cols={'Beta'})}
<div class="note"><b>Regime 结论应关注方向而非小数点：</b>wheel 往往在震荡、温和下跌或高 implied-vs-realized vol 环境中相对占优；在 QQQ 单边强牛市中，call overwrite 的机会成本通常最大；在快速崩盘中，put 端仍会接近股票风险。</div>

<h2 id="dd">6 · 回撤、尾部和恢复</h2>
<img src="{dd_chart}" alt="drawdown chart">
<h3>QQQ 最深 8 次回撤窗口内的策略表现</h3>
{dataframe_html(episode_table, pct_cols={'WindowReturn','WindowMaxDD'}, date_cols={'QQQPeak','QQQTrough','QQQRecovery'})}
<div class="kpis">
 <div class="kpi"><div class="v">{pct(balanced_stats['DailyCVaR5'])}</div><div class="l">Balanced daily CVaR 5%</div></div>
 <div class="kpi"><div class="v">{pct(qqq_stats['DailyCVaR5'])}</div><div class="l">QQQ daily CVaR 5%</div></div>
 <div class="kpi"><div class="v">{pct(balanced_stats['Ulcer'])}</div><div class="l">Balanced ulcer index</div></div>
 <div class="kpi"><div class="v">{pct(qqq_stats['Ulcer'])}</div><div class="l">QQQ ulcer index</div></div>
 <div class="kpi"><div class="v">{balanced_stats['Skew']:.2f}</div><div class="l">Balanced daily skew</div></div>
</div>
<p>回撤改善必须与恢复速度一起看：covered call 会在反弹初期限制恢复，put 指派则在跌势延续时把低 beta 迅速变成高 beta。最大回撤较浅并不保证更快回到高水位。</p>

<h2 id="robust">7 · 模型与实施稳健性</h2>
<p>Balanced 参数另扫：VXN 映射 0.9×/1.0×/1.1×、卖出价 haircut 2.5%/5%/10%、CSP collateral 50%/75%/100%。下表每行把三个 haircut 的最好与最坏结果压缩展示。</p>
{dataframe_html(robustness_summary, pct_cols={'MinCAGR','MaxCAGR','WorstMaxDD','MinVsBeta','MaxVsBeta','Collateral'}, num_cols={'IVMultiplier'})}
<div class="kpis">
 <div class="kpi"><div class="v">{pct(boot_point)}</div><div class="l">Annual mean vs beta-match</div></div>
 <div class="kpi"><div class="v">{pct(boot_low)}</div><div class="l">21D block bootstrap 2.5%</div></div>
 <div class="kpi"><div class="v">{pct(boot_high)}</div><div class="l">21D block bootstrap 97.5%</div></div>
</div>
<p>Bootstrap 对 balanced 减 static beta-match 的日收益差做 2,000 次 21 日区块抽样。它反映时间序列抽样误差，<b>不包含</b>真实 option chain、skew、early assignment、税费和成交冲击的模型误差；后者可能更大。</p>

<h2 id="audit">8 · 防泄漏审计、可复现性与最终判断</h2>
<ul>
 <li><b>无未来信息：</b>delta strike 用 t−1 的 QQQ/VXN/rate；在 t 收盘成交，且 t 当日不赚成交前收益。</li>
 <li><b>现金：</b>DTB3 使用上一可用观察值跨日复利；wheel 未投资 collateral 和 beta-match 剩余资金均赚同一 Treasury yield。</li>
 <li><b>Regime：</b>趋势和 VXN 分类滞后 1 日；历史阶段与 QQQ 回撤窗口只是事后诊断，不驱动仓位。</li>
 <li><b>静态 beta：</b>明确标成 ex-post attribution；滚动 comparator 使用至少 126 日历史并滞后 1 日。</li>
 <li><b>Survivorship：</b>单资产 QQQ 自 1999 年成立以来一直存在；样本从 VXN 可用日开始。仍有供应商回填/指数方法变更风险。</li>
 <li><b>未解决：</b>无历史 chain，因此不能验证真实 bid/ask、早行权、strike availability、波动率偏斜和期限结构。</li>
</ul>
<div class="{verdict_class}"><b>综合判断：</b>{verdict_text} 对实际投资，最稳妥的解释不是“wheel 打败 QQQ”，而是“用非线性的 option short-vol 暴露替换一部分 QQQ beta”。若目标是降低回撤，简单的 beta-matched QQQ+T-bill 通常更透明、成本更低、税务更简单；wheel 只有在真实成交后仍显示正的 beta-adjusted edge，才有充分理由承担额外复杂度。</div>
<h3>下一步门槛</h3>
<ol>
 <li>购买或取得至少 10–15 年带 bid/ask、IV、delta、open interest 的 QQQ option chain，按真实上市 strike/expiry 重跑。</li>
 <li>显式加入 American early assignment、ex-dividend、税务、pin/after-hours assignment 与账户保证金规则。</li>
 <li>参数在 pre-2022 冻结，再把 2022 以后作为真正 sealed holdout；不要用本报告全样本最优格子反向推荐。</li>
 <li>若进入 paper trading，逐笔保存模型 mid、真实 bid、成交概率和次日可实现平仓价；至少观察 6–12 个月。</li>
</ol>

<h2>9 · 数据与方法来源</h2>
<ul>
 <li><a href="https://www.invesco.com/us/financial-products/etfs/product-detail?productId=QQQ&amp;ticker=QQQ">Invesco QQQ product page</a>：QQQ 1999-03-10 成立、跟踪 Nasdaq-100、支持期权。</li>
 <li><a href="https://cdn.cboe.com/api/global/us_indices/governance/Volatility_Index_Methodology_Selected_Broad_Based_Index_Equity_and_ETF_Volatility_Indices.pdf">Cboe volatility-index methodology</a>：VXN 是 Nasdaq-100 的 30 日预期波动率指标。</li>
 <li><a href="https://www.theocc.com/clearance-and-settlement/clearing/etf-options">OCC ETF options specification</a>：标准合约 100 股、American-style、可在到期前任一交易日行权；这正是合成模型未充分覆盖的风险。</li>
 <li><a href="https://fred.stlouisfed.org/series/DTB3">FRED DTB3</a>：3-month Treasury bill secondary-market discount-basis rate，日频。</li>
 <li><a href="https://cdn.cboe.com/api/global/us_indices/governance/Cboe_NASDAQ_BuyWrite_Indices_Methodology.pdf">Cboe Nasdaq BuyWrite methodology</a>：covered-call benchmark 的方法参考，但本报告并未把 BXN 当作 wheel。</li>
</ul>
<p class="small">生成器：<code>scripts/qqq_wheel_study.py</code>；引擎：<code>src/alpha_lab/backtest/wheel.py</code>；结果：<code>data/results/qqq_wheel_strategy/</code>。仅供研究，不构成投资建议。</p>
</body></html>"""
    return html


def main() -> None:
    frame = prepare_market()
    qqq_returns = frame["QQQ"].pct_change().fillna(0.0).rename("QQQ buy & hold")
    cash_returns = frame["cash_return"].rename("3M T-bill cash")

    anchor_results = {name: run_one(frame, config) for name, config in ANCHORS.items()}
    grid, grid_returns = run_parameter_grid(frame, qqq_returns)
    sensitivity = run_sensitivity(frame, qqq_returns)

    returns: dict[str, pd.Series] = {
        "QQQ buy & hold": qqq_returns,
        "3M T-bill cash": cash_returns,
        **{name: result.returns for name, result in anchor_results.items()},
    }
    balanced = anchor_results["Balanced 20P/25C/21D"]
    beta, beta_match = beta_matched_returns(balanced.returns, qqq_returns, cash_returns)
    rolling_beta, rolling_match = rolling_beta_matched_returns(
        balanced.returns, qqq_returns, cash_returns
    )
    returns["Balanced beta-match"] = beta_match
    returns["Balanced rolling beta-match"] = rolling_match

    benchmark_rows = {
        name: performance_row(series, qqq_returns, cash_returns)
        for name, series in returns.items()
        if name != "Balanced rolling beta-match"
    }
    benchmark_metrics = pd.DataFrame(benchmark_rows).T
    benchmark_metrics.to_csv(OUT / "headline_metrics.csv")
    pd.DataFrame(returns).to_parquet(OUT / "strategy_returns.parquet")
    balanced.events.to_parquet(OUT / "balanced_events.parquet")
    balanced.state.rename("state").to_frame().join(balanced.delta_exposure).to_parquet(
        OUT / "balanced_state.parquet"
    )

    labels = regime_labels(frame)
    regime_returns = {
        name: returns[name]
        for name in [
            "QQQ buy & hold",
            "3M T-bill cash",
            "Defensive 10P/15C/21D",
            "Balanced 20P/25C/21D",
            "Premium 30P/35C/21D",
        ]
    }
    regime_metrics = pd.concat(
        [
            conditional_table(regime_returns, cash_returns, labels[column], column)
            for column in ["Trend", "Volatility", "Rate", "Combined"]
        ],
        ignore_index=True,
    )
    regime_metrics.to_csv(OUT / "regime_metrics.csv", index=False)
    period_metrics = period_table(
        {name: returns[name] for name in ["QQQ buy & hold", "Balanced 20P/25C/21D", "Balanced beta-match"]},
        qqq_returns,
        cash_returns,
    )
    period_metrics.to_csv(OUT / "period_metrics.csv", index=False)

    aligned_boot = pd.concat(
        [balanced.returns.rename("wheel"), beta_match.rename("match")], axis=1
    ).dropna()
    bootstrap = block_bootstrap_mean_ci(aligned_boot["wheel"] - aligned_boot["match"])

    report = render_report(
        frame,
        grid,
        sensitivity,
        anchor_results,
        returns,
        benchmark_metrics,
        period_metrics,
        regime_metrics,
        beta,
        beta_match,
        rolling_beta,
        rolling_match,
        bootstrap,
    )
    REPORT.write_text(report, encoding="utf-8")
    meta = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "sample_start": str(frame.index.min().date()),
        "sample_end": str(frame.index.max().date()),
        "observations": len(frame),
        "static_beta": beta,
        "bootstrap_annual_mean_vs_beta_match": {
            "point": bootstrap[0],
            "low_95": bootstrap[1],
            "high_95": bootstrap[2],
        },
        "anchors": {name: asdict(config) for name, config in ANCHORS.items()},
        "artifacts": {
            "report": str(REPORT.relative_to(ROOT)),
            "grid": str((OUT / "parameter_grid.csv").relative_to(ROOT)),
            "returns": str((OUT / "strategy_returns.parquet").relative_to(ROOT)),
        },
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"sample={frame.index.min().date()}..{frame.index.max().date()} n={len(frame)}")
    print(benchmark_metrics[["CAGR", "AnnVol", "MaxDD", "Beta", "VsBetaMatch"]].to_string())
    print(f"report={REPORT}")


if __name__ == "__main__":
    main()
