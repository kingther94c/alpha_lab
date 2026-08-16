"""Ways to limit equity drawdown, compared on one 30-year window in SGD.

The call-overlay grid asked "how much drawdown does this structure cost?". This
asks the question that actually matters: given you want equity-like returns with
less drawdown, and you will trade away upside to get it, which mechanism does
that most efficiently?

Five families are compared, all unhedged USD assets seen by a SGD holder:
  * do nothing clever — static index/deposit mixes, rebalanced monthly
  * buy protection — protective puts (pays the variance risk premium)
  * fund the protection — collars: buy the put, sell the call
  * sell volatility — CBOE PutWrite / BuyWrite (harvests the premium instead)
  * de-risk by rule — trailing vol target, 10-month trend, all option-free

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/downside_protection_compare.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.analytics.returns import max_drawdown_episode
from alpha_lab.backtest.option_overlay import (
    call_leg_multiples,
    load_market_inputs,
    overlay_nav,
    protected_index_returns,
)
from alpha_lab.data.loaders.yfinance import load_prices
from alpha_lab.portfolio.vol_target import vol_target_scalar
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

YEARS = 30
DEPOSIT = 0.04  # the user's stated cash assumption, held constant across every candidate
MONTHLY_DEPOSIT = (1 + DEPOSIT) ** (1 / 12) - 1

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)


def to_sgd(usd_returns: pd.Series, fx: pd.Series) -> pd.Series:
    """Translate a USD return stream into the SGD holder's experience."""
    fx_ret = fx.reindex(usd_returns.index.union(fx.index)).ffill().pct_change()
    return ((1 + usd_returns) * (1 + fx_ret.reindex(usd_returns.index)) - 1).dropna()


def stats(returns: pd.Series) -> dict:
    r = returns.dropna()
    nav = (1 + r).cumprod()
    years = len(r) / 12.0
    ep = max_drawdown_episode(nav)
    cagr = float(nav.iloc[-1]) ** (1 / years) - 1
    worst12 = float(((1 + r).rolling(12).apply(np.prod, raw=True) - 1).min())
    return {
        "CAGR": cagr,
        "Vol": float(r.std() * np.sqrt(12)),
        "MaxDD": ep["max_dd"],
        "DD len": f"{ep['n_underwater']}m{'' if ep['recovered'] else '+'}",
        "Calmar": cagr / abs(ep["max_dd"]) if ep["max_dd"] < 0 else float("nan"),
        "Worst 12m": worst12,
        "Terminal": float(nav.iloc[-1]),
    }


def build(market) -> dict[str, pd.Series]:
    """Every candidate as a stream of monthly USD returns."""
    idx = market.spot.index
    index_ret = (market.total_return.pct_change().dropna())
    cash = pd.Series(MONTHLY_DEPOSIT, index=index_ret.index)
    out: dict[str, pd.Series] = {}

    out["Cash — USD deposit 4%"] = cash
    out["Equity — S&P 500 total return"] = index_ret

    # --- static mixes: the bar every clever structure has to clear ----------
    for w in (0.3, 0.5, 0.7):
        out[f"Static mix — {w:.0%} equity / {1 - w:.0%} cash"] = w * index_ret + (1 - w) * cash

    # --- the structure originally asked about -------------------------------
    for weight in (0.02, 0.10):
        mult = call_leg_multiples(market, tenor_months=12, moneyness=0.05)["multiple"]
        nav = overlay_nav(mult, weight=weight, deposit_rate=DEPOSIT)
        out[f"Deposit + 12M 5% OTM calls, y={weight:.0%}"] = nav.pct_change().dropna()

    # --- buying protection outright: pays the variance risk premium ---------
    # Tenor is the whole story here. A 1-month put caps each month in isolation;
    # it cannot stop a 30-month grind like 2000-2002, where twelve consecutive
    # capped months still compound to a catastrophe.
    out["Protective put — 5% OTM, 1M roll"] = protected_index_returns(market, put_otm=0.05)
    out["Protective put — 10% OTM, 1M roll"] = protected_index_returns(market, put_otm=0.10)
    out["Protective put — 10% OTM, 3M roll"] = protected_index_returns(market, put_otm=0.10,
                                                                       tenor_months=3)
    out["Protective put — 10% OTM, 12M roll"] = protected_index_returns(market, put_otm=0.10,
                                                                        tenor_months=12)

    # --- collars: sell the upside you said you would give up ----------------
    for put_otm, call_otm in ((0.05, 0.05), (0.05, 0.10), (0.10, 0.05), (0.10, 0.10)):
        out[f"Collar — buy {put_otm:.0%} put / sell {call_otm:.0%} call, 1M"] = \
            protected_index_returns(market, put_otm=put_otm, call_otm=call_otm)
    out["Collar — buy 5% put / sell 10% call, 3M"] = protected_index_returns(
        market, put_otm=0.05, call_otm=0.10, tenor_months=3)
    for put_otm, call_otm in ((0.05, 0.10), (0.10, 0.10), (0.10, 0.15)):
        out[f"Collar — buy {put_otm:.0%} put / sell {call_otm:.0%} call, 12M"] = \
            protected_index_returns(market, put_otm=put_otm, call_otm=call_otm, tenor_months=12)

    # --- selling volatility instead of buying it (real CBOE indices) --------
    cboe = load_prices(["^PUT", "^BXM"], start="1994-01-01", auto_adjust=False)
    cboe = cboe.resample("ME").last().reindex(idx).pct_change().dropna()
    out["CBOE PutWrite (actual index)"] = cboe["^PUT"]
    out["CBOE BuyWrite (actual index)"] = cboe["^BXM"]

    # --- rule-based de-risking, no options at all ---------------------------
    daily = load_prices(["^SP500TR"], start="1994-01-01", auto_adjust=False)["^SP500TR"].dropna()
    daily_ret = daily.pct_change().dropna()
    for target in (0.10, 0.15):
        # Exposure decided from data up to t-1 only; capped at 1x (protection, not leverage).
        scalar = vol_target_scalar(daily_ret, target_vol=target, lookback_days=63,
                                   max_leverage=1.0).reindex(daily_ret.index).ffill()
        exposure = scalar.resample("ME").last().reindex(idx).ffill().shift(1)
        out[f"Vol target {target:.0%}, capped at 1x"] = (
            exposure * index_ret + (1 - exposure) * cash).dropna()

    # Faber-style trend: month-end close vs its own N-month average, acted on next
    # month. The 10-month version is the famous one, which is exactly why the
    # neighbours are shown too — a rule that only works at one lookback is noise.
    for window in (6, 8, 10, 12):
        signal = (market.spot > market.spot.rolling(window).mean()).shift(1)
        held = signal.reindex(index_ret.index).fillna(False).astype(float)
        out[f"Trend — {window}-month moving average"] = held * index_ret + (1 - held) * cash
        if window == 10:
            out["Trend 10M + collar 10/10"] = (
                held * out["Collar — buy 10% put / sell 10% call, 1M"].reindex(index_ret.index)
                + (1 - held) * cash).dropna()
            out["_trend10_exposure"] = held

    return out


def cash_rate_sensitivity(market, candidates: dict[str, pd.Series], names: list[str]) -> pd.DataFrame:
    """Re-price the candidates that park in cash at the rate USD actually paid.

    A flat 4% is a subsidy, and it lands hardest on whichever strategy sits in
    cash the most — which is precisely the de-risking rules that win the table.
    """
    index_ret = market.total_return.pct_change().dropna()
    real = np.expm1(market.rate.reindex(index_ret.index).ffill() / 12.0)
    rows = {}
    for name in names:
        held = candidates.get("_trend10_exposure") if name.startswith("Trend — 10") else None
        if held is None:
            continue
        adj = held * index_ret + (1 - held) * real
        rows[name] = {
            "cash-weighted months": float((1 - held).mean()),
            **{k: v for k, v in stats(to_sgd(adj.dropna(), market.fx)).items()
               if k in ("CAGR", "MaxDD", "Calmar")},
        }
    return pd.DataFrame(rows).T


def main() -> None:
    market = load_market_inputs(YEARS)
    fx = market.fx
    candidates = build(market)

    rows = {}
    for name, usd in candidates.items():
        if name.startswith("_"):
            continue
        sgd = to_sgd(usd.dropna(), fx)
        rows[name] = {**stats(sgd), "CAGR USD": stats(usd.dropna())["CAGR"],
                      "MaxDD USD": stats(usd.dropna())["MaxDD"]}
    table = pd.DataFrame(rows).T

    print(f"\n{'=' * 118}\nDownside protection, compared — SGD view, "
          f"{market.spot.index[0].date()} to {market.spot.index[-1].date()}")
    print(f"cash leg fixed at {DEPOSIT:.0%} for every candidate so the comparison is like-for-like")
    print("=" * 118)
    fmt = {c: "{:.2%}".format for c in ("CAGR", "Vol", "MaxDD", "Worst 12m", "CAGR USD", "MaxDD USD")}
    fmt |= {"Calmar": "{:.2f}".format, "Terminal": "{:.2f}x".format}
    ordered = table.sort_values("Calmar", ascending=False)
    print(ordered.to_string(formatters=fmt))

    sens = cash_rate_sensitivity(market, candidates, ["Trend — 10-month moving average"])
    if not sens.empty:
        print("\n--- the same winner, paid what USD cash actually paid ---")
        print(sens.to_string(formatters={"CAGR": "{:.2%}".format, "MaxDD": "{:.2%}".format,
                                         "Calmar": "{:.2f}".format,
                                         "cash-weighted months": "{:.0%}".format}))

    out = ensure_dir(REPORTS_DIR) / "downside_protection_compare.csv"
    table.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
