"""The 96/4 note: put 96% on deposit, spend its interest on S&P calls, reset annually.

96% x 1.04 = 99.84%, so the split *is* a one-year horizon — the structure has no
free parameters left except the strike, and whether you are willing to lock up
for longer than a year in exchange for a bigger budget.

Two grids, both x-axis = strike (the original question's axis):
  * participation — how much of the index move the carry buys
  * realised outcome — what that participation actually delivered over 30 years

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/carry_funded_note_grid.py
"""

from __future__ import annotations

import pandas as pd

from alpha_lab.analytics.returns import max_drawdown_episode
from alpha_lab.backtest.option_overlay import load_market_inputs, ppn_participation
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

YEARS = 30
DEPOSIT = 0.04
DEPOSIT_FRACTION = 0.96      # the user's rule, literally
MONEYNESS = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]
HORIZONS = [1, 2, 3, 5, 10]

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)


def split_for(horizon: int) -> float:
    """Deposit fraction that accretes back to par over ``horizon`` years."""
    return (1.0 + DEPOSIT) ** -horizon


def note_annual_returns(market, *, moneyness: float, deposit_fraction: float) -> pd.Series:
    """Annual returns of a one-year note, reset every twelve months.

    Return is ``deposit_fraction * (1+r) - 1`` plus participation times whatever
    the index gained above the strike. The first term is the floor and it is the
    only thing that can be negative — by 0.16% at the 96/4 split, by nothing at
    all if you fund it at 96.15%.
    """
    part = ppn_participation(market, horizon_years=1.0, deposit_rate=DEPOSIT,
                             moneyness=moneyness, price_at_deposit_rate=True,
                             deposit_fraction=deposit_fraction)
    idx = market.spot.index
    floor = deposit_fraction * (1.0 + DEPOSIT) - 1.0
    out = {}
    for i in range(0, len(idx) - 12, 12):
        t0, t1 = idx[i], idx[i + 12]
        move = float(market.spot[t1] / market.spot[t0]) - 1.0
        out[t1] = floor + float(part[t0]) * max(move - moneyness, 0.0)
    return pd.Series(out)


def to_sgd_annual(usd: pd.Series, fx: pd.Series) -> pd.Series:
    f = fx.reindex(usd.index.union(fx.index)).ffill().reindex(usd.index)
    return (1 + usd) * (f / f.shift(1)) - 1


def main() -> None:
    market = load_market_inputs(YEARS)
    idx = market.spot.index
    fx = market.fx

    print(f"\n{'=' * 112}\nThe 96/4 note — {idx[0].date()} to {idx[-1].date()}")
    print(f"96% on deposit at {DEPOSIT:.0%} accretes to {DEPOSIT_FRACTION * 1.04:.2%} in a year, "
          f"so the floor is {DEPOSIT_FRACTION * 1.04 - 1:+.2%} and the option budget is "
          f"{1 - DEPOSIT_FRACTION:.0%} of capital.")
    print("=" * 112)

    # --- grid 1: participation, strike x horizon ----------------------------
    part_grid = {}
    for h in HORIZONS:
        frac = DEPOSIT_FRACTION if h == 1 else split_for(h)
        row = {}
        for m in MONEYNESS:
            p = ppn_participation(market, horizon_years=h, deposit_rate=DEPOSIT, moneyness=m,
                                  price_at_deposit_rate=True, deposit_fraction=frac)
            row["ATM" if m == 0 else f"{m:.1%}".rstrip("0").rstrip(".") + "%" if False else
                ("ATM" if m == 0 else f"{m * 100:g}%")] = f"{p.mean():.0%}"
        part_grid[f"{h}y  ({1 - frac:.1%} budget)"] = row
    print("\n--- 1. Participation in the index move, by strike and horizon ---")
    print(pd.DataFrame(part_grid).T.to_string())

    # --- grid 2: realised outcome of the annual-reset note ------------------
    rows = {}
    for m in MONEYNESS:
        usd = note_annual_returns(market, moneyness=m, deposit_fraction=DEPOSIT_FRACTION)
        sgd = to_sgd_annual(usd, fx).dropna()
        n = len(usd)
        p = ppn_participation(market, horizon_years=1.0, deposit_rate=DEPOSIT, moneyness=m,
                              price_at_deposit_rate=True, deposit_fraction=DEPOSIT_FRACTION)
        dd_usd = max_drawdown_episode((1 + usd).cumprod())
        dd_sgd = max_drawdown_episode((1 + sgd).cumprod())
        rows["ATM" if m == 0 else f"{m * 100:g}% OTM"] = {
            "participation": f"{p.mean():.0%}",
            "USD CAGR": f"{float((1 + usd).prod()) ** (1 / n) - 1:.2%}",
            "USD worst yr": f"{usd.min():.2%}",
            "USD MaxDD": f"{dd_usd['max_dd']:.2%}",
            "yrs paying out": f"{float((usd > usd.min() + 1e-9).mean()):.0%}",
            "yrs beating 4%": f"{float((usd > DEPOSIT).mean()):.0%}",
            "SGD CAGR": f"{float((1 + sgd).prod()) ** (1 / len(sgd)) - 1:.2%}",
            "SGD worst yr": f"{sgd.min():.2%}",
            "SGD MaxDD": f"{dd_sgd['max_dd']:.2%}",
            "30y terminal SGD": f"{float((1 + sgd).prod()):.2f}x",
        }
    table = pd.DataFrame(rows).T
    print("\n--- 2. What the 96/4 annual-reset note actually returned, by strike ---")
    print(table.to_string())

    # --- the yardsticks -----------------------------------------------------
    dep_usd = pd.Series(DEPOSIT, index=note_annual_returns(
        market, moneyness=0.0, deposit_fraction=DEPOSIT_FRACTION).index)
    dep_sgd = to_sgd_annual(dep_usd, fx).dropna()
    ann_idx = market.total_return.reindex(idx).iloc[::12]
    idx_usd = ann_idx.pct_change().dropna()
    idx_sgd = to_sgd_annual(idx_usd, fx).dropna()
    print("\n--- 3. Yardsticks on the same annual grid ---")
    for name, u, s in (("USD deposit 4%", dep_usd, dep_sgd), ("S&P 500 total return", idx_usd, idx_sgd)):
        print(f"  {name:22s} USD CAGR {float((1 + u).prod()) ** (1 / len(u)) - 1:6.2%} | "
              f"SGD CAGR {float((1 + s).prod()) ** (1 / len(s)) - 1:6.2%} | "
              f"SGD worst yr {s.min():7.2%} | SGD MaxDD "
              f"{max_drawdown_episode((1 + s).cumprod())['max_dd']:7.2%} | "
              f"terminal {float((1 + s).prod()):.2f}x")

    out = ensure_dir(REPORTS_DIR) / "carry_funded_note_grid.csv"
    table.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
