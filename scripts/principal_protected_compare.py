"""What a deposit's carry can actually buy in upside — 30 years, SGD reporting.

The constraint: never risk principal, spend at most the deposit's interest.
That is a *budget*, and it is the whole story. A 4% deposit throws off 4% of
capital a year — 0.33% a month. The original grid spent 2-10% of capital every
month, which is 6x to 30x the entire risk budget, which is why every cell in it
was a wipeout.

Four ways to spend the carry, compared:
  * roll calls monthly at the correct budget (the original idea, rescaled)
  * buy one long-dated call and hold it (the classic principal-protected note)
  * annual reset — a fresh one-year note each year, floor ratchets to par
  * drawdown-constrained CPPI — no options, so no variance risk premium

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/principal_protected_compare.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.analytics.returns import max_drawdown_episode
from alpha_lab.backtest.option_overlay import (
    cppi_returns,
    grid_table,
    load_market_inputs,
    metric_table,
    ppn_cohort_outcomes,
    ppn_participation,
    run_grid,
)
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

YEARS = 30
DEPOSIT = 0.04
MONTHLY_DEPOSIT = (1 + DEPOSIT) ** (1 / 12) - 1
# 0.33%/month is exactly the 4% carry. Anything above it eats principal.
CARRY_WEIGHTS = [0.0033, 0.005, 0.0075, 0.01, 0.015]
CARRY_MONEYNESS = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20]
HORIZONS = [1, 2, 3, 5, 10]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def to_sgd(usd: pd.Series, fx: pd.Series) -> pd.Series:
    fx_ret = fx.reindex(usd.index.union(fx.index)).ffill().pct_change()
    return ((1 + usd) * (1 + fx_ret.reindex(usd.index)) - 1).dropna()


def stats(returns: pd.Series) -> dict:
    r = returns.dropna()
    nav = (1 + r).cumprod()
    ep = max_drawdown_episode(nav)
    cagr = float(nav.iloc[-1]) ** (12 / len(r)) - 1
    return {"CAGR": cagr, "Vol": float(r.std() * np.sqrt(12)), "MaxDD": ep["max_dd"],
            "DD len": f"{ep['n_underwater']}m{'' if ep['recovered'] else '+'}",
            "Calmar": cagr / abs(ep["max_dd"]) if ep["max_dd"] < 0 else float("nan"),
            "Terminal": float(nav.iloc[-1])}


def annual_reset_returns(market, *, moneyness: float = 0.0, consistent: bool = True) -> pd.Series:
    """A fresh 1-year note every year, as a series of *annual* returns.

    Each year: park the discounted principal, spend the carry on a one-year call,
    hold to expiry. The floor binds every twelve months, so the return can never
    be negative in USD — which is exactly the constraint, and exactly why the
    series has to be observed annually rather than mixed into a monthly table.
    """
    part = ppn_participation(market, horizon_years=1.0, deposit_rate=DEPOSIT,
                             moneyness=moneyness, price_at_deposit_rate=consistent)
    idx = market.spot.index
    out = {}
    for i in range(0, len(idx) - 12, 12):
        t0, t1 = idx[i], idx[i + 12]
        move = float(market.spot[t1] / market.spot[t0]) - 1.0
        out[t1] = float(part[t0]) * max(move - moneyness, 0.0)
    return pd.Series(out)


def main() -> None:
    market = load_market_inputs(YEARS)
    idx = market.spot.index
    index_ret = market.total_return.pct_change().dropna()
    cash = pd.Series(MONTHLY_DEPOSIT, index=index_ret.index)

    print(f"\n{'=' * 116}\nSpending only the carry — {idx[0].date()} to {idx[-1].date()}, SGD view")
    print(f"deposit {DEPOSIT:.0%}/yr = {MONTHLY_DEPOSIT:.3%}/month of capital. "
          f"The original grid's smallest cell (2%/month) spent {0.02 * 12 / DEPOSIT:.0f}x that.")
    print("=" * 116)

    # --- 1. participation a note could quote --------------------------------
    part_rows = []
    for h in HORIZONS:
        for m in (0.0, 0.05, 0.10):
            kw = dict(horizon_years=h, deposit_rate=DEPOSIT, moneyness=m)
            consistent = ppn_participation(market, **kw, price_at_deposit_rate=True)
            mixed = ppn_participation(market, **kw)
            part_rows.append({"horizon": f"{h}y", "strike": "ATM" if m == 0 else f"{m:.0%} OTM",
                              "budget": f"{1 - (1 + DEPOSIT) ** -h:.1%}",
                              "participation": f"{consistent.mean():.0%}",
                              "min": f"{consistent.min():.0%}", "max": f"{consistent.max():.0%}",
                              "if priced at market rates": f"{mixed.mean():.0%}"})
    print("\n--- 1. What participation the carry buys (buy once, hold to maturity) ---")
    print("    'participation' funds and prices both at 4% — internally consistent.")
    print("    the last column funds at 4% but prices at the rates that prevailed, which "
          "double-counts the carry.")
    print(pd.DataFrame(part_rows).set_index(["horizon", "strike"]).to_string())

    # --- 2. realised outcomes of held-to-maturity notes ----------------------
    print("\n--- 2. Held-to-maturity outcomes, every start month (SGD multiples) ---")
    coh_rows = []
    for h in HORIZONS:
        c = ppn_cohort_outcomes(market, horizon_years=h, deposit_rate=DEPOSIT,
                                price_at_deposit_rate=True)
        coh_rows.append({
            "horizon": f"{h}y", "windows": len(c),
            "note median": f"{c['note SGD'].median():.2f}x",
            "note worst": f"{c['note SGD'].min():.2f}x",
            "note best": f"{c['note SGD'].max():.2f}x",
            "beat deposit": f"{float((c['note SGD'] > c['deposit SGD']).mean()):.0%}",
            "beat index TR": f"{float((c['note SGD'] > c['index TR SGD']).mean()):.0%}",
            "index TR median": f"{c['index TR SGD'].median():.2f}x",
            "USD note worst": f"{c['note USD'].min():.2f}x",
        })
    print(pd.DataFrame(coh_rows).set_index("horizon").to_string())

    # --- 3. the original structure, rescaled to the actual budget ------------
    grid = run_grid(market, tenors=[12], moneyness=CARRY_MONEYNESS,
                    weights=CARRY_WEIGHTS, deposit_rate=DEPOSIT)
    print("\n--- 3. Monthly-rolled 12M calls at carry-scale budgets | MaxDD (length) SGD ---")
    print(grid_table(grid, 12, currency="sgd").to_string())
    print("\n--- 3b. same cells | CAGR SGD (deposit alone = 3.67%) ---")
    print(metric_table(grid, 12, "cagr_sgd").to_string())

    # --- 3c. the annual-reset note, observed annually -----------------------
    ann = annual_reset_returns(market)
    ann_sgd = to_sgd(ann, market.fx.reindex(ann.index.union(market.fx.index)).ffill())
    dep_ann = pd.Series(DEPOSIT, index=ann.index)
    ann_part = ppn_participation(market, horizon_years=1.0, deposit_rate=DEPOSIT,
                                 price_at_deposit_rate=True).mean()
    print(f"\n--- 3c. Annual-reset 1y ATM note, {len(ann)} yearly resets ---")
    print(f"  participation {ann_part:.0%} | USD return never negative by construction: "
          f"min {ann.min():.2%}, median {ann.median():.2%}, max {ann.max():.2%}")
    print(f"  USD CAGR {float((1 + ann).prod()) ** (1 / len(ann)) - 1:.2%} vs deposit "
          f"{DEPOSIT:.2%} | years beating the deposit: {float((ann > DEPOSIT).mean()):.0%}")
    print(f"  SGD CAGR {float((1 + ann_sgd).prod()) ** (1 / len(ann_sgd)) - 1:.2%} | "
          f"worst SGD year {ann_sgd.min():.2%} (the floor is a USD floor)")
    del dep_ann

    # --- 4. continuously-marked alternatives --------------------------------
    streams = {"Cash — USD deposit 4%": cash,
               "Equity — S&P 500 TR": index_ret}
    for m in (3, 4, 6):
        for dd in (0.05, 0.10, 0.20):
            streams[f"CPPI m={m}, {dd:.0%} floor"] = cppi_returns(
                index_ret, cash, multiplier=m, max_drawdown=dd)

    best = grid.sort_values("cagr_sgd", ascending=False).iloc[0]
    streams[f"Monthly 12M calls, {best.moneyness:.1%} OTM, y={best.weight:.2%}"] = None

    rows = {}
    for name, usd in streams.items():
        if usd is None:
            rows[name] = {"CAGR": best.cagr_sgd, "Vol": float("nan"), "MaxDD": best.maxdd_sgd,
                          "DD len": f"{int(best.ddlen_sgd)}m{'' if best.ddrecovered_sgd else '+'}",
                          "Calmar": best.cagr_sgd / abs(best.maxdd_sgd),
                          "Terminal": best.terminal_sgd}
            continue
        rows[name] = stats(to_sgd(usd.dropna(), market.fx))
    table = pd.DataFrame(rows).T.sort_values("Calmar", ascending=False)
    print("\n--- 4. Continuously-marked comparison (SGD) ---")
    print(table.to_string(formatters={c: "{:.2%}".format for c in ("CAGR", "Vol", "MaxDD")}
                          | {"Calmar": "{:.2f}".format, "Terminal": "{:.2f}x".format}))

    out = ensure_dir(REPORTS_DIR) / "principal_protected_compare.csv"
    table.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
