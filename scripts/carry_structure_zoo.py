"""What shapes the carry can buy — every structure sized to risk exactly the same budget.

The constraint fixes the risk, not the instrument: 96% on deposit, and whatever
the option book loses at its worst is exactly covered by the interest. That makes
a long call, a call spread, a short put spread and a seagull directly comparable
— same risk, different payoff shape.

Two families sit at opposite ends:
  * participation — buy calls; you lose the budget in flat years and win big in
    strong ones. Uncapped, low hit rate.
  * coupon — sell puts; you earn a fixed amount unless the market falls hard.
    Capped, high hit rate, and it collects the variance risk premium instead of
    paying it.

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/carry_structure_zoo.py
"""

from __future__ import annotations

import pandas as pd

from alpha_lab.analytics.returns import max_drawdown_episode
from alpha_lab.backtest.option_overlay import load_market_inputs, structured_note_returns
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

DEPOSIT = 0.04
HORIZON = 1.0

# (label, family, legs) — legs are (kind, signed quantity, strike offset from spot).
STRUCTURES: list[tuple[str, str, tuple]] = [
    ("Long ATM call", "participation", (("call", 1, 0.00),)),
    ("Long 5% OTM call", "participation", (("call", 1, 0.05),)),
    ("Long 10% OTM call", "participation", (("call", 1, 0.10),)),
    ("Call spread ATM / +10%", "capped participation",
     (("call", 1, 0.00), ("call", -1, 0.10))),
    ("Call spread ATM / +15%", "capped participation",
     (("call", 1, 0.00), ("call", -1, 0.15))),
    ("Call spread ATM / +20%", "capped participation",
     (("call", 1, 0.00), ("call", -1, 0.20))),
    ("Call spread ATM / +30%", "capped participation",
     (("call", 1, 0.00), ("call", -1, 0.30))),
    ("Call spread +5% / +25%", "capped participation",
     (("call", 1, 0.05), ("call", -1, 0.25))),
    ("Short put spread ATM / -20%", "coupon",
     (("put", -1, 0.00), ("put", 1, -0.20))),
    ("Short put spread -5% / -25%", "coupon",
     (("put", -1, -0.05), ("put", 1, -0.25))),
    ("Short put spread -10% / -30%", "coupon",
     (("put", -1, -0.10), ("put", 1, -0.30))),
    ("Risk reversal: long ATM call, short -20%/-30% put spread", "funded participation",
     (("call", 1, 0.00), ("put", -1, -0.20), ("put", 1, -0.30))),
    ("Risk reversal: long ATM call, short -10%/-25% put spread", "funded participation",
     (("call", 1, 0.00), ("put", -1, -0.10), ("put", 1, -0.25))),
    ("Seagull: long ATM call, short +25% call, short -20%/-30% put spread", "funded, capped",
     (("call", 1, 0.00), ("call", -1, 0.25), ("put", -1, -0.20), ("put", 1, -0.30))),
    ("Ratio: long 2x ATM call, short 3x +15% call", "convex, capped",
     (("call", 2, 0.00), ("call", -3, 0.15))),
]

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)


def to_sgd(usd: pd.Series, fx: pd.Series) -> pd.Series:
    f = fx.reindex(usd.index.union(fx.index)).ffill().reindex(usd.index)
    return (1 + usd) * (f / f.shift(1)) - 1


def main() -> None:
    market = load_market_inputs(30)
    idx = market.spot.index
    fx = market.fx

    print(f"\n{'=' * 150}\nWhat the carry can buy — {idx[0].date()} to {idx[-1].date()}, "
          f"every structure risking exactly the interest on a {DEPOSIT:.0%} deposit")
    print("=" * 150)

    # Payoff shape of each structure at a few index outcomes, plus realised history.
    rows = {}
    for label, family, legs in STRUCTURES:
        df = structured_note_returns(market, legs, deposit_rate=DEPOSIT, horizon_years=HORIZON)
        if df.empty:
            continue
        usd = df["return"]
        sgd = to_sgd(usd, fx).dropna()
        n = len(usd)
        rows[label] = {
            "family": family,
            "size": f"{df['size'].mean():.0%}",
            "budget": f"{df['budget spent'].mean():+.1%}",
            "USD CAGR": float((1 + usd).prod()) ** (1 / n) - 1,
            "worst yr": float(usd.min()),
            "best yr": float(usd.max()),
            "hit >4%": float((usd > DEPOSIT).mean()),
            "SGD CAGR": float((1 + sgd).prod()) ** (1 / len(sgd)) - 1,
            "SGD MaxDD": max_drawdown_episode((1 + sgd).cumprod())["max_dd"],
            "terminal": float((1 + sgd).prod()),
        }

    table = pd.DataFrame(rows).T
    for c in ("USD CAGR", "worst yr", "best yr", "hit >4%", "SGD CAGR", "SGD MaxDD"):
        table[c] = table[c].astype(float)
    table = table.sort_values("SGD CAGR", ascending=False)
    fmt = {c: "{:.2%}".format for c in ("USD CAGR", "worst yr", "best yr", "SGD CAGR", "SGD MaxDD")}
    fmt["hit >4%"] = "{:.0%}".format
    fmt["terminal"] = "{:.2f}x".format
    print(table.to_string(formatters=fmt))

    # Yardsticks on the same annual reset grid.
    dep = pd.Series(DEPOSIT, index=structured_note_returns(
        market, (("call", 1, 0.0),), deposit_rate=DEPOSIT)["return"].index)
    dep_s = to_sgd(dep, fx).dropna()
    ann = market.total_return.reindex(idx).iloc[::12].pct_change().dropna()
    ann_s = to_sgd(ann, fx).dropna()
    print(f"\n  USD deposit 4%        SGD CAGR {float((1 + dep_s).prod()) ** (1 / len(dep_s)) - 1:.2%} "
          f"| SGD MaxDD {max_drawdown_episode((1 + dep_s).cumprod())['max_dd']:.2%} "
          f"| terminal {float((1 + dep_s).prod()):.2f}x")
    print(f"  S&P 500 total return  SGD CAGR {float((1 + ann_s).prod()) ** (1 / len(ann_s)) - 1:.2%} "
          f"| SGD MaxDD {max_drawdown_episode((1 + ann_s).cumprod())['max_dd']:.2%} "
          f"| terminal {float((1 + ann_s).prod()):.2f}x")

    # What each shape pays at a few index outcomes, using the latest quote.
    print("\n--- payoff shape: annual return if the index does X (latest pricing) ---")
    moves = [-0.30, -0.20, -0.10, 0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    shape = {}
    for label, _, legs in STRUCTURES:
        df = structured_note_returns(market, legs, deposit_rate=DEPOSIT, horizon_years=HORIZON)
        if df.empty:
            continue
        size, cost = float(df["size"].iloc[-1]), float(df["cost"].iloc[-1])
        growth = 1.0 + DEPOSIT
        row = {}
        for mv in moves:
            end = 1.0 + mv
            payoff = sum(q * (max(end - (1 + o), 0.0) if k == "call" else max((1 + o) - end, 0.0))
                         for k, q, o in legs)
            row[f"{mv:+.0%}"] = (1.0 - size * cost) * growth - 1.0 + size * payoff
        shape[label] = row
    print(pd.DataFrame(shape).T.to_string(formatters={c: "{:+.1%}".format for c in
                                                      [f"{m:+.0%}" for m in moves]}))

    # Where does the cap stop helping? A tighter cap buys more size in the range
    # the index usually lands in, and gives away the tail. If the optimum sits at
    # the edge of the tested range it is a fitted parameter; if it turns, it is a
    # real trade-off with an interior answer.
    print("\n--- cap sweep: long ATM call, short call at +X ---")
    sweep = {}
    for cap in [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60, None]:
        legs = (("call", 1, 0.0),) if cap is None else (("call", 1, 0.0), ("call", -1, cap))
        df = structured_note_returns(market, legs, deposit_rate=DEPOSIT, horizon_years=HORIZON)
        usd, sgd = df["return"], to_sgd(df["return"], fx).dropna()
        sweep["uncapped" if cap is None else f"+{cap:.1%}".replace(".0", "")] = {
            "size": f"{df['size'].mean():.0%}",
            "USD CAGR": float((1 + usd).prod()) ** (1 / len(usd)) - 1,
            "SGD CAGR": float((1 + sgd).prod()) ** (1 / len(sgd)) - 1,
            "best yr": float(usd.max()),
            "yrs capped out": float((df["index move"] > (cap if cap else 99)).mean()),
            "terminal": float((1 + sgd).prod()),
        }
    sw = pd.DataFrame(sweep).T
    print(sw.to_string(formatters={"USD CAGR": "{:.2%}".format, "SGD CAGR": "{:.2%}".format,
                                   "best yr": "{:.2%}".format, "yrs capped out": "{:.0%}".format,
                                   "terminal": "{:.2f}x".format}))

    # Same sweep on the two halves of the sample — a cap level that only works in
    # one regime is a bet on that regime, not a structural edge.
    print("\n--- cap sweep by half-sample (SGD CAGR) ---")
    halves = {}
    for cap in [0.05, 0.075, 0.10, 0.15, 0.20, 0.30, None]:
        legs = (("call", 1, 0.0),) if cap is None else (("call", 1, 0.0), ("call", -1, cap))
        df = structured_note_returns(market, legs, deposit_rate=DEPOSIT, horizon_years=HORIZON)
        s = to_sgd(df["return"], fx).dropna()
        first, second = s[s.index < "2011-08-01"], s[s.index >= "2011-08-01"]
        halves["uncapped" if cap is None else f"+{cap:.1%}".replace(".0", "")] = {
            "1996-2011": float((1 + first).prod()) ** (1 / len(first)) - 1,
            "2011-2026": float((1 + second).prod()) ** (1 / len(second)) - 1,
        }
    print(pd.DataFrame(halves).T.to_string(formatters={c: "{:.2%}".format
                                                       for c in ("1996-2011", "2011-2026")}))

    out = ensure_dir(REPORTS_DIR) / "carry_structure_zoo.csv"
    table.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
