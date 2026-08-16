"""Defined-outcome ("buffer") ETFs: how they work, do we reproduce them, are they better?

Mechanism. A buffer fund holds the index synthetically through FLEX options and
wraps it in a put spread plus a sold call, reset on a fixed annual date:

    long forward  +  long put at -protect_from  -  put at -buffer  -  call at +cap

The package must cost exactly the fund's capital, and that single condition pins
the cap. Deeper protection leaves less premium over, so the cap falls. Holding the
index synthetically also forgoes the dividend, and that forgone yield is a real
part of what pays for the protection.

Note what falls out of that: a **100% buffer** fund has no sold put at all, so the
condition reduces to ``call_ATM - call_cap = 1 - e^-rT`` — a carry-funded ATM call
spread. The "100% Buffer" ETFs on the market are exactly the structure this
project arrived at independently; the partial-buffer funds are different points on
the same frontier, trading a slice of downside for a much higher cap.

Three questions, in order:
  1. does the replication reproduce real funds?  (validate on 10 funds, 2018-2026)
  2. what does the frontier look like over 30 years?
  3. does any buffer level beat the carry-funded call spread?

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/buffer_etf_study.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.analytics.returns import max_drawdown_episode
from alpha_lab.backtest.option_overlay import (
    MarketInputs,
    buffer_fund_outcomes,
    buffer_payoff,
    load_market_inputs,
    solve_buffer_cap,
    structured_cohort_outcomes,
)
from alpha_lab.data.loaders.fred import discount_rate_to_daily_rate, load_series
from alpha_lab.data.loaders.yfinance import load_prices
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

DEPOSIT = 0.04
# Measured on 36 outcome periods where a real fund ran past its cap:
# modelled caps average 15.7% against 13.0% observed.
CAP_HAIRCUT = 0.83

# ticker -> (label, buffer, protect_from, reset month, annual fee)
FUNDS = {
    "BJUL": ("Innovator Buffer Jul", 0.09, 0.00, 8, 0.0079),
    "BAPR": ("Innovator Buffer Apr", 0.09, 0.00, 4, 0.0079),
    "PJUL": ("Innovator Power Buffer Jul", 0.15, 0.00, 8, 0.0079),
    "PAPR": ("Innovator Power Buffer Apr", 0.15, 0.00, 4, 0.0079),
    "POCT": ("Innovator Power Buffer Oct", 0.15, 0.00, 10, 0.0079),
    "PJAN": ("Innovator Power Buffer Jan", 0.15, 0.00, 1, 0.0079),
    "JULT": ("AllianzIM Buffer20 Jul", 0.20, 0.00, 7, 0.0074),
    "DJUL": ("FT Vest Deep Buffer Jul", 0.30, 0.05, 7, 0.0085),
    "UJUL": ("Innovator Ultra Buffer Jul", 0.35, 0.05, 8, 0.0079),
    "UAPR": ("Innovator Ultra Buffer Apr", 0.35, 0.05, 4, 0.0079),
}

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def load_daily_market(start: str = "2016-01-01") -> MarketInputs:
    """Business-daily market state, so replication can price on the real reset dates."""
    px = load_prices(["^GSPC", "^VIX", "^SP500TR", "^SKEW"], start="2014-01-01", auto_adjust=False)
    fred = load_series(["DEXSIUS", "DTB3"], start="2014-01-01")
    rate = np.log1p(discount_rate_to_daily_rate(fred["DTB3"].dropna())) * 365.0
    df = pd.concat({"spot": px["^GSPC"].dropna(), "vix": px["^VIX"].dropna() / 100.0,
                    "total_return": px["^SP500TR"].dropna(), "skew": px["^SKEW"].dropna(),
                    "fx": fred["DEXSIUS"].dropna(), "rate": rate}, axis=1).ffill().dropna()
    div = (np.log(df["total_return"]).diff(252) - np.log(df["spot"]).diff(252)).clip(0.005, 0.05)
    df = df.assign(div=div).dropna().loc[start:]
    return MarketInputs(spot=df["spot"], vix=df["vix"], div_yield=df["div"], fx=df["fx"],
                        total_return=df["total_return"], skew=df["skew"], rate=df["rate"])


def outcome_periods(index: pd.DatetimeIndex, reset_month: int, first: pd.Timestamp):
    """First trading day of ``reset_month`` each year, from the fund's first reset."""
    years = range(first.year, index[-1].year + 1)
    starts = []
    for y in years:
        window = index[(index >= pd.Timestamp(y, reset_month, 1)) &
                       (index < pd.Timestamp(y, reset_month, 1) + pd.DateOffset(months=1))]
        if len(window):
            starts.append(window[0])
    starts = [s for s in starts if s >= first]
    return list(zip(starts, starts[1:], strict=False))


def validate(market: MarketInputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the replication to each real fund, outcome period by outcome period."""
    nav = load_prices(list(FUNDS), start="2018-01-01", auto_adjust=True)
    per_period, per_fund = [], []

    for ticker, (label, buffer, pfrom, month, fee) in FUNDS.items():
        series = nav[ticker].dropna()
        if series.empty:
            continue
        common = market.spot.index.intersection(series.index)
        periods = outcome_periods(common, month, series.index[0] + pd.Timedelta(days=5))
        errs = []
        for t0, t1 in periods:
            cap = CAP_HAIRCUT * solve_buffer_cap(market, t0, buffer=buffer, protect_from=pfrom)
            move = float(market.spot[t1] / market.spot[t0]) - 1.0
            model = buffer_payoff(move, cap=cap, buffer=buffer, protect_from=pfrom) - fee
            actual = float(series[t1] / series[t0]) - 1.0
            errs.append(model - actual)
            per_period.append({"fund": ticker, "buffer": f"{pfrom:.0%}-{buffer:.0%}",
                               "start": t0.date(), "end": t1.date(), "index move": move,
                               "modelled cap": cap, "model": model, "actual": actual,
                               "error": model - actual})
        if errs:
            per_fund.append({"fund": ticker, "name": label,
                             "buffer": f"{pfrom:.0%}-{buffer:.0%}", "periods": len(errs),
                             "mean cap": np.mean([p["modelled cap"] for p in per_period
                                                  if p["fund"] == ticker]),
                             "mean error": float(np.mean(errs)),
                             "mean abs error": float(np.mean(np.abs(errs))),
                             "worst error": float(max(errs, key=abs))})
    return pd.DataFrame(per_period), pd.DataFrame(per_fund).set_index("fund")


def main() -> None:
    daily = load_daily_market()
    print(f"\n{'=' * 132}\nDefined-outcome (buffer) ETFs — mechanism, replication, and 30 years")
    print("=" * 132)

    # --- 1. validation --------------------------------------------------------
    periods, funds = validate(daily)
    print("\n--- 1. Replication vs the real funds, per outcome period ---")
    print(funds.to_string(formatters={"mean cap": "{:.1%}".format, "mean error": "{:+.2%}".format,
                                      "mean abs error": "{:.2%}".format,
                                      "worst error": "{:+.2%}".format}))
    print(f"\n  pooled: {len(periods)} fund-periods | mean error "
          f"{periods['error'].mean():+.2%} | mean abs error {periods['error'].abs().mean():.2%} | "
          f"corr(model, actual) {periods['model'].corr(periods['actual']):.4f}")
    r2 = 1 - ((periods["model"] - periods["actual"]) ** 2).sum() / \
        ((periods["actual"] - periods["actual"].mean()) ** 2).sum()
    print(f"  R^2 of modelled vs realised outcome-period return: {r2:.4f}")
    print("\n  worst 6 misses:")
    print(periods.reindex(periods["error"].abs().sort_values(ascending=False).index)
          .head(6)[["fund", "start", "end", "index move", "modelled cap", "model", "actual", "error"]]
          .to_string(index=False, formatters={c: "{:+.2%}".format for c in
                                              ("index move", "model", "actual", "error")}
                     | {"modelled cap": "{:.1%}".format}))

    # --- 2. thirty-year frontier ---------------------------------------------
    market = load_market_inputs(30)
    fx = market.fx
    rows = {}
    specs = [("No protection (index, capped)", 0.0, 0.0),
             ("Buffer 9%", 0.09, 0.0), ("Buffer 15%", 0.15, 0.0), ("Buffer 20%", 0.20, 0.0),
             ("Buffer 30%", 0.30, 0.0), ("Deep buffer 5-30%", 0.30, 0.05),
             ("Ultra buffer 5-35%", 0.35, 0.05), ("Buffer 50%", 0.50, 0.0),
             ("Buffer 100% (full protection)", 1.00, 0.0)]
    for label, buf, pfrom in specs:
        if buf == 0.0:
            continue
        df = buffer_fund_outcomes(market, buffer=buf, protect_from=pfrom, fee=0.0,
                                  cap_haircut=CAP_HAIRCUT)
        rows[label] = {
            "mean cap": float(df["cap"].mean()), "min cap": float(df["cap"].min()),
            "median USD": float(df["return usd"].median()),
            "worst USD": float(df["return usd"].min()),
            "median SGD": float(df["return sgd"].median()),
            "worst SGD": float(df["return sgd"].min()),
            "positive USD yrs": float((df["return usd"] >= 0).mean()),
            "beat deposit": float((df["return usd"] > DEPOSIT).mean()),
        }
    # Our own structure, on the same overlapping-cohort basis.
    for cap, lbl in ((0.10, "Ours: carry-funded ATM call spread +10%"),
                     (0.15, "Ours: carry-funded ATM call spread +15%")):
        d = structured_cohort_outcomes(market, (("call", 1, 0.0), ("call", -1, cap)),
                                       deposit_rate=DEPOSIT, horizon_years=1.0)
        r_usd, r_sgd = d["multiple usd"] - 1, d["multiple sgd"] - 1
        rows[lbl] = {"mean cap": cap, "min cap": cap,
                     "median USD": float(r_usd.median()), "worst USD": float(r_usd.min()),
                     "median SGD": float(r_sgd.median()), "worst SGD": float(r_sgd.min()),
                     "positive USD yrs": float((r_usd >= -1e-9).mean()),
                     "beat deposit": float((r_usd > DEPOSIT).mean())}

    tbl = pd.DataFrame(rows).T.sort_values("median SGD", ascending=False)
    print("\n--- 2. Thirty years, every overlapping one-year outcome period (no fee) ---")
    print(tbl.to_string(formatters={c: "{:.2%}".format for c in tbl.columns}))

    # --- 3. compounded, with the fee a real fund charges ---------------------
    print("\n--- 3. Compounded through non-overlapping annual resets, 0.79% fee on the funds ---")
    comp = {}
    for label, buf, pfrom in specs:
        if buf == 0.0:
            continue
        df = buffer_fund_outcomes(market, buffer=buf, protect_from=pfrom, fee=0.0079,
                                  dates=market.spot.index[::12], cap_haircut=CAP_HAIRCUT)
        comp[label] = df
    for cap, lbl in ((0.10, "Ours: carry-funded ATM call spread +10%"),):
        d = structured_cohort_outcomes(market, (("call", 1, 0.0), ("call", -1, cap)),
                                       deposit_rate=DEPOSIT, horizon_years=1.0)
        d = d.loc[d.index.isin(market.spot.index[::12])]
        comp[lbl] = pd.DataFrame({"return usd": d["multiple usd"] - 1,
                                  "return sgd": d["multiple sgd"] - 1}, index=d.index)

    out_rows = {}
    for label, df in comp.items():
        u, s = df["return usd"], df["return sgd"]
        out_rows[label] = {
            "USD CAGR": float((1 + u).prod()) ** (1 / len(u)) - 1,
            "SGD CAGR": float((1 + s).prod()) ** (1 / len(s)) - 1,
            "worst yr USD": float(u.min()), "worst yr SGD": float(s.min()),
            "SGD MaxDD": max_drawdown_episode((1 + s).cumprod())["max_dd"],
            "terminal SGD": float((1 + s).prod()),
        }
    ann_idx = market.total_return.reindex(market.spot.index).iloc[::12].pct_change().dropna()
    ann_fx = fx.reindex(ann_idx.index)
    idx_sgd = (1 + ann_idx) * (ann_fx / ann_fx.shift(1)) - 1
    out_rows["S&P 500 total return"] = {
        "USD CAGR": float((1 + ann_idx).prod()) ** (1 / len(ann_idx)) - 1,
        "SGD CAGR": float((1 + idx_sgd.dropna()).prod()) ** (1 / len(idx_sgd.dropna())) - 1,
        "worst yr USD": float(ann_idx.min()), "worst yr SGD": float(idx_sgd.min()),
        "SGD MaxDD": max_drawdown_episode((1 + idx_sgd.dropna()).cumprod())["max_dd"],
        "terminal SGD": float((1 + idx_sgd.dropna()).prod())}
    comp_tbl = pd.DataFrame(out_rows).T.sort_values("SGD CAGR", ascending=False)
    print(comp_tbl.to_string(formatters={c: "{:.2%}".format for c in comp_tbl.columns
                                         if c != "terminal SGD"}
                             | {"terminal SGD": "{:.2f}x".format}))

    d = ensure_dir(REPORTS_DIR)
    periods.to_csv(d / "buffer_etf_validation.csv", index=False)
    comp_tbl.to_csv(d / "buffer_etf_30y.csv")
    print(f"\nwrote {d / 'buffer_etf_validation.csv'} and {d / 'buffer_etf_30y.csv'}")


if __name__ == "__main__":
    main()
