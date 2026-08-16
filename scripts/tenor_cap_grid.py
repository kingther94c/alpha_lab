"""Horizon x cap: the two levers that actually move a carry-funded note.

Horizon sets the budget — a longer note has more carry to spend. The cap sets how
far that budget is stretched — selling the tail buys size in the range the index
usually lands in. They interact, and neither in isolation is the answer.

Every cell is an ATM call spread funded so its worst case leaves the note flat at
maturity, evaluated over every overlapping start month.

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/tenor_cap_grid.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.backtest.option_overlay import load_market_inputs, structured_cohort_outcomes
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

DEPOSIT = 0.04
HORIZONS = [1, 2, 3, 5]
CAPS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00, None]

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)


def legs_for(cap: float | None) -> tuple:
    base = (("call", 1, 0.0),)
    return base if cap is None else base + (("call", -1, cap),)


def cap_label(cap: float | None) -> str:
    return "uncapped" if cap is None else f"+{cap:.0%}"


def main() -> None:
    market = load_market_inputs(30)
    results = {}
    for h in HORIZONS:
        for cap in CAPS:
            df = structured_cohort_outcomes(market, legs_for(cap), deposit_rate=DEPOSIT,
                                            horizon_years=h)
            if df.empty:
                continue
            ann_sgd = df["multiple sgd"] ** (1 / h) - 1
            results[(h, cap_label(cap))] = {
                "size": float(df["size"].mean()),
                "cap/yr": np.nan if cap is None else (1 + cap) ** (1 / h) - 1,
                "median ann USD": float(df["annualised usd"].median()),
                "median ann SGD": float(ann_sgd.median()),
                "worst ann SGD": float(ann_sgd.min()),
                "best ann SGD": float(ann_sgd.max()),
                "beat deposit": float((df["multiple usd"] > df["deposit"]).mean()),
                "windows": len(df),
            }

    tbl = pd.DataFrame(results).T
    tbl.index.names = ["horizon", "cap"]

    print(f"\n{'=' * 128}\nHorizon x cap — carry-funded ATM call spread, "
          f"{market.spot.index[0].date()} to {market.spot.index[-1].date()}")
    print(f"deposit {DEPOSIT:.0%}; each note sized so its worst case returns exactly par at maturity")
    print("=" * 128)

    for metric, fmt in (("median ann SGD", "{:.2%}"), ("size", "{:.0%}"),
                        ("worst ann SGD", "{:.2%}"), ("beat deposit", "{:.0%}")):
        grid = tbl[metric].unstack(level=1)[[cap_label(c) for c in CAPS]]
        print(f"\n--- {metric} ---")
        show = fmt.format
        print(grid.map(lambda v, f=show: f(v) if pd.notna(v) else "").to_string())

    # The cap only means something relative to the horizon: +10% over five years is
    # a far tighter leash than +10% over one.
    print("\n--- annualised cap (what the ceiling is worth per year) ---")
    ann_cap = tbl["cap/yr"].unstack(level=1)[[cap_label(c) for c in CAPS]]
    print(ann_cap.map(lambda v: f"{v:.1%}" if pd.notna(v) else "—").to_string())

    best = tbl["median ann SGD"].idxmax()
    print(f"\nbest cell: horizon {best[0]}y, cap {best[1]} -> "
          f"{tbl.loc[best, 'median ann SGD']:.2%} median annualised SGD, "
          f"size {tbl.loc[best, 'size']:.0%}, worst {tbl.loc[best, 'worst ann SGD']:.2%}")

    dep_sgd = (market.fx.iloc[-1] / market.fx.iloc[0]) ** (1 / 30) * (1 + DEPOSIT) - 1
    print(f"deposit yardstick in SGD: {dep_sgd:.2%}/yr")

    out = ensure_dir(REPORTS_DIR) / "tenor_cap_grid.csv"
    tbl.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
