"""Design the note once the first x% of loss is accepted as a deductible.

Conceding the shallow slice changes the shape qualitatively, not just numerically.
With a deductible ``a`` and full protection below it, the payoff is

    m >= 0        min(m, cap)
    -a <= m < 0   m
    m < -a        -a          <-- maximum annual loss is exactly a, always

so the worst case is a constant, independent of how far the index falls and — unlike
a partial buffer — independent of which month the note resets. That is the property
that makes it worth having.

By put-call parity the package is the same deposit-plus-call-spread trade the project
already arrived at, with the lower strike moved from 100 to (100-a):

    deposit  (1-a) * e^(-rT)      +      call spread  C(1-a) - C(1+cap)

Two questions: how deep should the deductible be, and at what tenor.

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/deductible_note_design.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.analytics.options import (
    ask_price,
    atm_vol,
    bid_price,
    bs_call,
    bs_vega,
    half_spread_price,
    skew_index_slope,
    standardised_moneyness,
    surface_vol,
)
from alpha_lab.backtest.option_overlay import (
    buffer_fund_outcomes,
    load_market_inputs,
    solve_buffer_cap,
)
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

CAP_HAIRCUT = 0.83
DEDUCTIBLES = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def sweep(market, tenor: float = 1.0) -> pd.DataFrame:
    """Deductible sweep with full protection below it (buffer = 100%)."""
    rows = []
    for a in DEDUCTIBLES:
        df = buffer_fund_outcomes(market, buffer=1.0, protect_from=a, horizon_years=tenor,
                                  cap_haircut=CAP_HAIRCUT)
        u, s = df["return usd"], df["return sgd"]
        ann = (1 + u) ** (1 / tenor) - 1
        rows.append({
            "deductible": f"−{a:.1%}".replace(".0", ""),
            "mean cap": float(df["cap"].mean()),
            "cap p10": float(df["cap"].quantile(0.10)),
            "median": float(u.median()),
            "mean": float(u.mean()),
            "worst": float(u.min()),
            "loss years": float((u < -1e-9).mean()),
            "median ann": float(ann.median()),
            "SGD median": float(s.median()),
        })
    return pd.DataFrame(rows).set_index("deductible")


def leg_spec(market, *, deductible: float, tenor: float) -> dict:
    """Exactly what to trade today, per unit of capital."""
    t = market.spot.index[-1]
    spot, r, q = float(market.spot[t]), float(market.rate[t]), float(market.div_yield[t])
    vix, slope = float(market.vix[t]), float(skew_index_slope(market.skew[t]))
    cap = CAP_HAIRCUT * solve_buffer_cap(market, t, buffer=1.0, protect_from=deductible,
                                         horizon_years=t if False else tenor)

    def quote(offset: float, side: str) -> float:
        k = spot * (1.0 + offset)
        vol = float(surface_vol(spot, k, tenor, vix, slope=slope))
        x = float(standardised_moneyness(spot, k, tenor, atm_vol(vix, tenor)))
        hs = float(half_spread_price(bs_vega(spot, k, tenor, r, q, vol), x))
        mid = float(bs_call(spot, k, tenor, r, q, vol))
        return (float(ask_price(mid, hs)) if side == "buy" else max(float(bid_price(mid, hs)), 0.0))

    lower, upper = -deductible, cap
    buy, sell = quote(lower, "buy") / spot, quote(upper, "sell") / spot
    deposit = (1.0 - deductible) * np.exp(-r * tenor)
    return {"spot": spot, "cap": cap, "lower strike": spot * (1 + lower),
            "upper strike": spot * (1 + upper), "deposit share": deposit,
            "spread cost": buy - sell, "check": deposit + buy - sell}


def main() -> None:
    market = load_market_inputs(30)
    out = ensure_dir(REPORTS_DIR)

    print(f"\n{'=' * 116}\nNote design with a deductible — {market.spot.index[0].date()} to "
          f"{market.spot.index[-1].date()}\n{'=' * 116}")

    for tenor in (1.0, 2.0, 3.0):
        s = sweep(market, tenor)
        print(f"\n--- deductible sweep, {tenor:.0f}-year notes (full protection below the "
              f"deductible) ---")
        print(s.to_string(formatters={c: "{:.2%}".format for c in s.columns}))
        s.to_csv(out / f"deductible_sweep_{tenor:.0f}y.csv")

    print("\n--- the shape's defining property: worst case is flat in the crash size ---")
    for a in (0.0, 0.05, 0.10):
        df = buffer_fund_outcomes(market, buffer=1.0, protect_from=a, cap_haircut=CAP_HAIRCUT)
        worst_by_align = [float(df["return usd"].iloc[o::12].min()) for o in range(12)]
        print(f"  deductible −{a:.0%}: worst annual outcome across all 12 reset alignments "
              f"ranges {min(worst_by_align):+.2%} to {max(worst_by_align):+.2%}  "
              f"(spread {max(worst_by_align) - min(worst_by_align):.2%})")

    print("\n--- what to trade today, per unit of capital ---")
    for a in (0.05, 0.10):
        for tenor in (1.0, 2.0):
            sp = leg_spec(market, deductible=a, tenor=tenor)
            print(f"\n  deductible −{a:.0%}, {tenor:.0f}-year, SPX at {sp['spot']:.0f}")
            print(f"    deposit {sp['deposit share']:.2%} of capital at the risk-free rate")
            print(f"    buy  SPX {tenor:.0f}y call, strike {sp['lower strike']:.0f} "
                  f"({-a:+.0%} vs spot)")
            print(f"    sell SPX {tenor:.0f}y call, strike {sp['upper strike']:.0f} "
                  f"({sp['cap']:+.1%} vs spot)  <- this is your cap")
            print(f"    net spread cost {sp['spread cost']:.2%} of capital; "
                  f"deposit + spread = {sp['check']:.4f}")

    # --- how the available funds compare to the chosen shape -----------------
    print("\n--- the packaged alternatives, on the same 30 years (0.79% fee applied) ---")
    rows = []
    specs = [("Self-built: −5% deductible, full protection", 1.00, 0.05, 0.0),
             ("Self-built: −10% deductible, full protection", 1.00, 0.10, 0.0),
             ("Innovator Ultra Buffer  (−5% → −35%)", 0.35, 0.05, 0.0079),
             ("FT Vest Deep Buffer  (−5% → −30%)", 0.30, 0.05, 0.0085),
             ("Innovator Power Buffer  (0 → −15%)", 0.15, 0.00, 0.0079),
             ("Innovator 100% Buffer  (0 → −100%)", 1.00, 0.00, 0.0079)]
    for label, b, pf, fee in specs:
        df = buffer_fund_outcomes(market, buffer=b, protect_from=pf, fee=fee,
                                  cap_haircut=CAP_HAIRCUT)
        u, s = df["return usd"], df["return sgd"]
        worst_align = min(float(u.iloc[o::12].min()) for o in range(12))
        rows.append({"structure": label, "mean cap": float(df["cap"].mean()),
                     "median USD": float(u.median()), "median SGD": float(s.median()),
                     "worst (any start)": float(u.min()),
                     "worst (unluckiest reset)": worst_align,
                     "loss years": float((u < -1e-9).mean())})
    comp = pd.DataFrame(rows).set_index("structure")
    print(comp.to_string(formatters={c: "{:.2%}".format for c in comp.columns}))
    comp.to_csv(out / "deductible_vs_funds.csv")
    print(f"\nwrote CSVs to {out}")


if __name__ == "__main__":
    main()
