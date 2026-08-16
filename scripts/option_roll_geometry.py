"""Option choice and roll mechanics for defined-outcome structures: theory, then data.

The self-financing condition for a structure that protects from -a to -B and caps
at +c collapses, via put-call parity, to one identity:

    C(1-a) - C(1+c) - P(1-B) = 1 - e^{-rT}

Everything about the parameter space follows from differentiating it. Four
predictions, each tested against 30 years of modelled prices and, where a real
instrument exists, against the instrument.

  P1  dc/dB = N(-d2(K_B)) / N(d2(K_c))   — the marginal cap bought by giving up a
      unit of protection is a ratio of risk-neutral probabilities, so it collapses
      as the buffer deepens: deep protection is cheap to hold and worth little to sell.
  P2  dc/da uses N(-d2) near the money (~0.4-0.5), so surrendering the *first* few
      percent of protection is several times more efficient than surrendering the
      same width deep down.
  P3  participation ~ sqrt(T), damped by the upward vol term structure, because the
      budget grows like rT while an ATM option costs ~0.4*sigma*sqrt(T).
  P4  rolling early destroys the floor — the payoff is only defined at expiry — so
      the real choice is one reset versus a ladder of staggered resets.

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/option_roll_geometry.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from alpha_lab.analytics.options import atm_vol, skew_index_slope, surface_vol
from alpha_lab.analytics.returns import max_drawdown_episode
from alpha_lab.backtest.option_overlay import (
    buffer_fund_outcomes,
    load_market_inputs,
    ppn_participation,
    protected_index_returns,
    solve_buffer_cap,
)
from alpha_lab.data.loaders.yfinance import load_prices
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

DEPOSIT = 0.04
CAP_HAIRCUT = 0.83
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def d2(market, date, offset: float, t: float) -> float:
    """Risk-neutral d2 at a strike ``(1+offset) * spot``, on the fitted surface."""
    s = float(market.spot[date])
    k = s * (1.0 + offset)
    r, q, vix = float(market.rate[date]), float(market.div_yield[date]), float(market.vix[date])
    vol = float(surface_vol(s, k, t, vix, slope=float(skew_index_slope(market.skew[date]))))
    return float((np.log(s / k) + (r - q - 0.5 * vol**2) * t) / (vol * np.sqrt(t)))


def marginal_rate(market, date, *, protect_from: float, buffer: float, t: float = 1.0,
                  wrt: str = "buffer") -> tuple[float, float]:
    """Closed-form dc/dB (or dc/da) and the cap it is evaluated at."""
    cap = CAP_HAIRCUT * solve_buffer_cap(market, date, buffer=buffer,
                                         protect_from=protect_from, horizon_years=t)
    strike = -buffer if wrt == "buffer" else -protect_from
    # A 100% buffer sells a zero-strike put: worthless, so the last increment of
    # protection raises nothing and the marginal rate is zero by construction.
    numer = 0.0 if strike <= -0.999 else float(ndtr(-d2(market, date, strike, t)))
    return numer / float(ndtr(d2(market, date, cap, t))), cap


def main() -> None:
    market = load_market_inputs(30)
    idx = market.spot.index
    dates = idx[::6]          # every six months keeps the analytics runs quick
    out_dir = ensure_dir(REPORTS_DIR)

    print(f"\n{'=' * 120}\nOption geometry — theory against data, "
          f"{idx[0].date()} to {idx[-1].date()}\n{'=' * 120}")

    # ---- P1: marginal exchange rate, predicted vs measured -------------------
    print("\n--- P1. dc/dB: closed form vs finite difference on the solver ---")
    rows = []
    grid = [0.05, 0.09, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00]
    for b in grid:
        pred = np.mean([marginal_rate(market, d, protect_from=0.0, buffer=b)[0] for d in dates])
        # finite difference: how much cap does one more point of buffer cost?
        h = 0.01
        lo = np.mean([CAP_HAIRCUT * solve_buffer_cap(market, d, buffer=max(b - h, 1e-4)) for d in dates])
        hi = np.mean([CAP_HAIRCUT * solve_buffer_cap(market, d, buffer=min(b + h, 1.0)) for d in dates])
        meas = (lo - hi) / (min(b + h, 1.0) - max(b - h, 1e-4))
        cap = np.mean([CAP_HAIRCUT * solve_buffer_cap(market, d, buffer=b) for d in dates])
        rows.append({"buffer": f"{b:.0%}", "mean cap": cap,
                     "dc/dB predicted": pred, "dc/dB measured": meas})
    p1 = pd.DataFrame(rows).set_index("buffer")
    print(p1.to_string(formatters={"mean cap": "{:.2%}".format,
                                   "dc/dB predicted": "{:.3f}".format,
                                   "dc/dB measured": "{:.3f}".format}))
    print(f"  correlation predicted vs measured: "
          f"{p1['dc/dB predicted'].corr(p1['dc/dB measured']):.4f}")

    # ---- P2: shallow protection is the efficient thing to surrender ----------
    print("\n--- P2. dc/da vs dc/dB at the same buffer depth ---")
    rows = []
    for b in (0.15, 0.20, 0.30, 0.35):
        ra, _ = np.mean([marginal_rate(market, d, protect_from=0.0, buffer=b, wrt="protect")[0]
                         for d in dates]), None
        rb = np.mean([marginal_rate(market, d, protect_from=0.0, buffer=b)[0] for d in dates])
        c0 = np.mean([CAP_HAIRCUT * solve_buffer_cap(market, d, buffer=b) for d in dates])
        c5 = np.mean([CAP_HAIRCUT * solve_buffer_cap(market, d, buffer=b, protect_from=0.05)
                      for d in dates])
        rows.append({"buffer": f"{b:.0%}", "cap, protect from 0": c0,
                     "cap, protect from -5%": c5, "cap gained": c5 - c0,
                     "realised rate per pt": (c5 - c0) / 0.05,
                     "dc/da predicted": ra, "dc/dB predicted": rb})
    p2 = pd.DataFrame(rows).set_index("buffer")
    print(p2.to_string(formatters={c: "{:.2%}".format for c in
                                   ("cap, protect from 0", "cap, protect from -5%", "cap gained")}
                       | {c: "{:.3f}".format for c in
                          ("realised rate per pt", "dc/da predicted", "dc/dB predicted")}))

    # ---- P3: participation against tenor -------------------------------------
    print("\n--- P3. participation vs sqrt(T) ---")
    rows = []
    base = None
    for t in (0.25, 0.5, 1, 2, 3, 5, 10):
        p = ppn_participation(market, horizon_years=t, deposit_rate=DEPOSIT,
                              price_at_deposit_rate=True).mean()
        base = p if base is None else base
        v = np.mean([float(atm_vol(market.vix[d], t)) for d in dates])
        rows.append({"tenor": f"{t}y" if t >= 1 else f"{int(t * 12)}m",
                     "participation": float(p),
                     "pure sqrt(T) from 3m": float(base) * np.sqrt(t / 0.25),
                     "ATM vol at T": v,
                     "budget": 1 - (1 + DEPOSIT) ** -t})
    p3 = pd.DataFrame(rows).set_index("tenor")
    print(p3.to_string(formatters={c: "{:.1%}".format for c in p3.columns}))
    print("  participation grows, but below the sqrt(T) line — the vol term structure damps it.")

    # ---- P4: roll scheme ------------------------------------------------------
    print("\n--- P4. hold to expiry vs ladder vs constant-maturity (early roll) ---")

    def cohorts(buffer: float, pfrom: float, t_years: int) -> pd.DataFrame:
        return buffer_fund_outcomes(market, buffer=buffer, protect_from=pfrom,
                                    horizon_years=t_years, cap_haircut=CAP_HAIRCUT)

    def to_sgd_window(df: pd.DataFrame) -> pd.Series:
        return df["return sgd"]

    rows = {}
    for label, buf, pf in (("Buffer 15%", 0.15, 0.0), ("Buffer 100%", 1.0, 0.0)):
        co = cohorts(buf, pf, 1)
        # (a) single annual reset — one cohort, everything rides on one entry date
        single = co.loc[co.index.isin(idx[::12])]
        # (b) ladder — 12 monthly cohorts; over any 12-month window each matures once,
        #     so the ladder's realised return is the mean of those 12 outcomes, exactly.
        lad_usd = co["return usd"].rolling(12).mean().dropna()
        lad_sgd = co["return sgd"].rolling(12).mean().dropna()
        lad_annual_usd = lad_usd.iloc[::12]
        lad_annual_sgd = lad_sgd.iloc[::12]
        rows[f"{label} — single annual reset"] = {
            "USD CAGR": float((1 + single["return usd"]).prod()) ** (1 / len(single)) - 1,
            "SGD CAGR": float((1 + single["return sgd"]).prod()) ** (1 / len(single)) - 1,
            "worst yr USD": float(single["return usd"].min()),
            "sd of entry cap": float(co["cap"].std()),
            "SGD MaxDD": max_drawdown_episode((1 + single["return sgd"]).cumprod())["max_dd"],
        }
        rows[f"{label} — 12-cohort ladder"] = {
            "USD CAGR": float((1 + lad_annual_usd).prod()) ** (1 / len(lad_annual_usd)) - 1,
            "SGD CAGR": float((1 + lad_annual_sgd).prod()) ** (1 / len(lad_annual_sgd)) - 1,
            "worst yr USD": float(lad_usd.min()),
            "sd of entry cap": float(co["cap"].rolling(12).mean().std()),
            "SGD MaxDD": max_drawdown_episode((1 + lad_annual_sgd).cumprod())["max_dd"],
        }
    # (c) constant maturity — roll a 12M collar every month, never held to expiry
    for label, pot, cot in (("Collar 10/10, monthly roll of 12M", 0.10, 0.10),
                            ("Collar 5/10, monthly roll of 12M", 0.05, 0.10)):
        r = protected_index_returns(market, put_otm=pot, call_otm=cot, tenor_months=12)
        fx = market.fx.reindex(r.index)
        s = (1 + r) * (fx / fx.shift(1)) - 1
        s = s.dropna()
        rows[f"{label} (no floor)"] = {
            "USD CAGR": float((1 + r).prod()) ** (12 / len(r)) - 1,
            "SGD CAGR": float((1 + s).prod()) ** (12 / len(s)) - 1,
            "worst yr USD": float(((1 + r).rolling(12).apply(np.prod, raw=True) - 1).min()),
            "sd of entry cap": float("nan"),
            "SGD MaxDD": max_drawdown_episode((1 + s).cumprod())["max_dd"],
        }
    p4 = pd.DataFrame(rows).T
    print(p4.to_string(formatters={c: "{:.2%}".format for c in
                                   ("USD CAGR", "SGD CAGR", "worst yr USD", "SGD MaxDD")}
                       | {"sd of entry cap": "{:.2%}".format}))

    # ---- ladder validated against the one real laddered fund ------------------
    print("\n--- P4b. the ladder against BUFR (FT Vest Laddered Buffer, 12 monthly series) ---")
    bufr = load_prices(["BUFR"], start="2020-01-01", auto_adjust=True)["BUFR"].dropna()
    bm = bufr.resample("ME").last().reindex(idx).dropna()
    co = cohorts(0.10, 0.0, 1)          # BUFR ladders ~10% buffer series
    model = co["return usd"].rolling(12).mean().dropna()
    common = bm.pct_change(12).dropna().index.intersection(model.index)
    if len(common) > 6:
        a, m = bm.pct_change(12).reindex(common), model.reindex(common)
        print(f"  {len(common)} overlapping 12-month windows, {common.min().date()} to "
              f"{common.max().date()}")
        print(f"  actual CAGR {float((1 + a).prod()) ** (12 / len(a) / 12) - 1:.2%} vs "
              f"model {float((1 + m).prod()) ** (12 / len(m) / 12) - 1:.2%}")
        print(f"  mean error {float((m - a).mean()):+.2%} | corr {float(m.corr(a)):.3f} | "
              f"mean abs error {float((m - a).abs().mean()):.2%}")

    # ---- the parameter map ----------------------------------------------------
    print("\n--- The map: what each (protect-from, buffer) corner delivers over 30 years ---")
    rows = []
    for pf in (0.0, 0.05, 0.10):
        for b in (0.10, 0.15, 0.20, 0.30, 1.00):
            if b <= pf:
                continue
            df = buffer_fund_outcomes(market, buffer=b, protect_from=pf,
                                      cap_haircut=CAP_HAIRCUT, dates=idx[::12])
            u, s = df["return usd"], df["return sgd"]
            rows.append({"protect from": f"−{pf:.0%}", "buffer to": f"−{b:.0%}",
                         "mean cap": float(df["cap"].mean()),
                         "USD CAGR": float((1 + u).prod()) ** (1 / len(u)) - 1,
                         "SGD CAGR": float((1 + s).prod()) ** (1 / len(s)) - 1,
                         "worst yr USD": float(u.min()),
                         "SGD MaxDD": max_drawdown_episode((1 + s).cumprod())["max_dd"]})
    pmap = pd.DataFrame(rows).set_index(["protect from", "buffer to"])
    print(pmap.to_string(formatters={c: "{:.2%}".format for c in pmap.columns}))

    p1.to_csv(out_dir / "geometry_marginal_rate.csv")
    p4.to_csv(out_dir / "geometry_roll_scheme.csv")
    pmap.to_csv(out_dir / "geometry_parameter_map.csv")
    print(f"\nwrote three CSVs to {out_dir}")


if __name__ == "__main__":
    main()
