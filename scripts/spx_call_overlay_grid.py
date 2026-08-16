"""SGD investor: USD deposit + monthly-rolled OTM S&P 500 calls — 30-year grid.

Runs the (tenor x moneyness x call budget) grid, prints every table to stdout and
writes a self-contained report to ``reports/spx_call_overlay_grid.html``.

Setup under test (as specified):
  * reporting currency SGD, everything held in USD
  * (100 - y)% of wealth in a USD fixed deposit at a flat 4% annualised
  * y% of wealth buys OTM SPX calls, rebalanced constant-mix every month-end
  * rolled monthly; tenors 1M / 3M / 12M
  * moneyness 5..40% OTM, call budget y = 2..10%

Run:
  $env:PYTHONPATH="src"; & D:\\conda\\envs\\py313\\python.exe scripts/spx_call_overlay_grid.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_lab.analytics.options import (
    ATM_VIX_RATIO,
    LONG_RUN_VOL,
    MULTIPLIER,
    SKEW_SLOPE,
    SPREAD_BASE_VOLPTS,
    VAR_KAPPA,
    ask_price,
    atm_vol,
    bs_call,
    bs_vega,
    half_spread_price,
    skew_index_slope,
    standardised_moneyness,
    surface_vol,
)
from alpha_lab.analytics.returns import max_drawdown_episode
from alpha_lab.backtest.option_overlay import (
    call_leg_multiples,
    cboe_write_replication,
    format_cell,
    grid_table,
    load_market_inputs,
    metric_table,
    run_grid,
)
from alpha_lab.data.loaders.yfinance import load_prices
from alpha_lab.utils.paths import REPORTS_DIR, ensure_dir

YEARS = 30
TENORS = [1, 3, 12]
MONEYNESS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
WEIGHTS = [0.02, 0.04, 0.06, 0.08, 0.10]
DEPOSIT = 0.04

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)


def load_cboe_write_indices() -> pd.DataFrame:
    """Month-end CBOE BuyWrite (BXM) and PutWrite (PUT) index levels."""
    px = load_prices(["^BXM", "^PUT"], start="1994-01-01", auto_adjust=False)
    return px.resample("ME").last().rename(columns={"^BXM": "bxm", "^PUT": "put"}).dropna()


def benchmarks(market, deposit_rate: float) -> pd.DataFrame:
    """Reference points the grid has to be judged against."""
    idx = market.spot.index
    months = np.arange(len(idx))
    fx_rel = market.fx / market.fx.iloc[0]

    navs = {
        "USD deposit 4% (USD)": pd.Series((1 + deposit_rate) ** (months / 12.0), index=idx),
        "USD deposit 4% (SGD)": pd.Series((1 + deposit_rate) ** (months / 12.0), index=idx) * fx_rel,
        "S&P 500 price (SGD)": market.spot / market.spot.iloc[0] * fx_rel,
        "S&P 500 total return (SGD)": market.total_return / market.total_return.iloc[0] * fx_rel,
        "USDSGD spot": fx_rel,
    }

    rows = []
    years = (idx[-1] - idx[0]).days / 365.25
    for name, nav in navs.items():
        ep = max_drawdown_episode(nav)
        rows.append({
            "series": name,
            "CAGR": f"{float(nav.iloc[-1]) ** (1 / years) - 1:.2%}",
            "terminal x": f"{float(nav.iloc[-1]):.2f}",
            "MaxDD (length)": format_cell(ep["max_dd"], ep["n_underwater"], ep["recovered"]),
            "peak": str(ep["peak"].date()) if ep["peak"] is not None else "",
            "trough": str(ep["trough"].date()) if ep["trough"] is not None else "",
        })
    return pd.DataFrame(rows).set_index("series")


def leg_diagnostics(market) -> pd.DataFrame:
    """Per-(tenor, moneyness) behaviour of the call leg itself, before sizing."""
    rows = []
    for tenor in TENORS:
        for m in MONEYNESS:
            legs = call_leg_multiples(market, tenor_months=tenor, moneyness=m)
            mult = legs["multiple"]
            rows.append({
                "tenor": f"{tenor}M",
                "OTM": f"{m:.0%}",
                "mean multiple": f"{mult.mean():.3f}",
                "mean gross (no cost)": f"{legs['multiple_gross'].mean():.3f}",
                "months in profit": f"{float((mult > 1).mean()):.1%}",
                "months total loss": f"{float((mult == 0).mean()):.1%}",
                "sub-tick / unlisted": f"{legs['untradeable'].mean():.1%}",
                "best month": f"{mult.max():.1f}x",
            })
    return pd.DataFrame(rows).set_index(["tenor", "OTM"])


def sensitivity(market, weight: float, moneyness_pick: float) -> pd.DataFrame:
    """Stress the assumptions that actually drive the answer.

    The first block is the uncalibrated model, to show what the CBOE-PUT fit
    changed. The rest stress each surviving assumption: the ATM anchor (pinned
    on PUT, so the tightest), the smile slope (pinned on nothing, so the
    loosest), the spread, the 12M term-structure extrapolation, and the flat 4%
    deposit — the user's stated assumption rather than what USD rates paid.
    """
    scenarios = {
        "base (calibrated)": {},
        "uncalibrated: sigma_ATM = VIX": {"vol_kwargs": {"vix_ratio": 1.0, "long_run_vol": 0.195,
                                                         "kappa": 2.0}},
        "ATM anchor 0.76x VIX": {"vol_kwargs": {"vix_ratio": 0.76}},
        "ATM anchor 0.85x VIX": {"vol_kwargs": {"vix_ratio": 0.85}},
        "flat vol (no call skew)": {"vol_kwargs": {"slope": 0.0, "curv": 0.0}},
        "smile half as steep": {"vol_kwargs": {"slope": SKEW_SLOPE * 0.5}},
        "smile 1.5x steeper": {"vol_kwargs": {"slope": SKEW_SLOPE * 1.5, "curv": 0.06}},
        "half spread": {"spread_scale": 0.5},
        "double spread": {"spread_scale": 2.0},
        "long-run vol 20.5%": {"vol_kwargs": {"long_run_vol": 0.205}},
        "long-run vol 26.5%": {"vol_kwargs": {"long_run_vol": 0.265}},
        "deposit 2.4% (period average)": {"deposit_rate": 0.024},
    }
    rows = []
    for name, kw in scenarios.items():
        deposit = kw.pop("deposit_rate", DEPOSIT)
        g = run_grid(market, tenors=TENORS, moneyness=[moneyness_pick], weights=[weight],
                     deposit_rate=deposit, **kw)
        for _, r in g.iterrows():
            rows.append({
                "scenario": name,
                "tenor": f"{int(r['tenor']):>2d}M",
                "MaxDD SGD (length)": format_cell(r["maxdd_sgd"], r["ddlen_sgd"], r["ddrecovered_sgd"]),
                "CAGR SGD": f"{r['cagr_sgd']:.2%}",
                "terminal x": f"{r['terminal_sgd']:.2f}",
            })
    out = pd.DataFrame(rows).pivot(index="scenario", columns="tenor").reorder_levels([1, 0], axis=1)
    return out.reindex(columns=[f"{t:>2d}M" for t in TENORS], level=0).reindex(list(scenarios))


def contract_granularity(market) -> pd.DataFrame:
    """Smallest portfolio that can actually buy one contract at today's index level.

    The grid assumes fractional contracts. One SPX contract is 100x the index, so
    at a 2% call budget the required account is 50x a single premium — which for
    the near-the-money long-dated strikes is not a small number.
    """
    spot, vix = float(market.spot.iloc[-1]), float(market.vix.iloc[-1])
    rate, q = float(market.rate.iloc[-1]), float(market.div_yield.iloc[-1])
    rows = []
    for tenor in TENORS:
        for m in MONEYNESS:
            years, strike = tenor / 12.0, spot * (1 + m)
            vol = float(surface_vol(spot, strike, years, vix,
                                    slope=float(skew_index_slope(market.skew.iloc[-1]))))
            hs = float(half_spread_price(bs_vega(spot, strike, years, rate, q, vol),
                                         float(standardised_moneyness(
                                             spot, strike, years, atm_vol(vix, years)))))
            premium = float(ask_price(float(bs_call(spot, strike, years, rate, q, vol)), hs)) * MULTIPLIER
            rows.append({"tenor": f"{tenor}M", "OTM": f"{m:.0%}",
                         "1 contract costs": f"${premium:,.0f}",
                         "min account @ y=2%": f"${premium / 0.02:,.0f}",
                         "min account @ y=10%": f"${premium / 0.10:,.0f}"})
    return pd.DataFrame(rows).set_index(["tenor", "OTM"])


def efficiency(grid: pd.DataFrame, market, deposit_rate: float, tenor: int) -> pd.DataFrame:
    """What each cell buys you *over just holding the deposit*, per unit of pain.

    The right question is never "what is the drawdown" on its own — it is how
    much extra return the extra drawdown bought.
    """
    idx = market.spot.index
    months = np.arange(len(idx))
    base_nav = pd.Series((1 + deposit_rate) ** (months / 12.0), index=idx) * (market.fx / market.fx.iloc[0])
    years = (idx[-1] - idx[0]).days / 365.25
    base_cagr = float(base_nav.iloc[-1]) ** (1 / years) - 1
    base_dd = max_drawdown_episode(base_nav)["max_dd"]

    sub = grid[grid["tenor"] == tenor].copy()
    sub["cell"] = [
        f"{(r.cagr_sgd - base_cagr) * 100:+.2f} / {(r.maxdd_sgd - base_dd) * 100:+.1f}"
        for r in sub.itertuples()
    ]
    out = sub.pivot(index="weight", columns="moneyness", values="cell")
    out.index = [f"{w:.0%}" for w in out.index]
    out.columns = [f"{m:.0%}" for m in out.columns]
    out.index.name = "call budget"
    out.columns.name = "OTM"
    return out


def _html_table(df: pd.DataFrame, title: str, note: str = "") -> str:
    note_html = f"<p class='note'>{note}</p>" if note else ""
    return f"<h3>{title}</h3>{note_html}{df.to_html(classes='grid', border=0, escape=False)}"


def main() -> None:
    market = load_market_inputs(YEARS)
    start, end = market.spot.index[0].date(), market.spot.index[-1].date()

    print(f"\n{'=' * 100}\nSGD investor | USD deposit @ {DEPOSIT:.0%} + monthly-rolled OTM SPX calls")
    print(f"window {start} -> {end}  ({len(market.spot) - 1} monthly rolls)")
    print(f"SPX {market.spot.iloc[0]:.0f} -> {market.spot.iloc[-1]:.0f} | "
          f"USDSGD {market.fx.iloc[0]:.4f} -> {market.fx.iloc[-1]:.4f} | "
          f"VIX mean {market.vix.mean():.1%} | div yield mean {market.div_yield.mean():.2%}")
    print(f"vol surface: sigma_ATM = {ATM_VIX_RATIO} x VIX (fitted on CBOE PUT), long-run "
          f"{LONG_RUN_VOL:.2%}, kappa {VAR_KAPPA}, mean skew slope {SKEW_SLOPE} (SKEW-driven), "
          f"ATM half-spread {SPREAD_BASE_VOLPTS} vol pts")
    print(f"pricing risk-free: DTB3, mean {market.rate.mean():.2%} (deposit leg assumed "
          f"{DEPOSIT:.0%})\n{'=' * 100}")

    valid = cboe_write_replication(market, load_cboe_write_indices())
    print("\n--- SURFACE VALIDATION vs real traded option prices ---")
    print(valid.to_string(formatters={c: "{:.2%}".format for c in
                                      ("actual CAGR", "model CAGR", "gap", "tracking error")}))

    bench = benchmarks(market, DEPOSIT)
    print("\n--- BENCHMARKS ---")
    print(bench.to_string())

    diag = leg_diagnostics(market)
    print("\n--- CALL LEG DIAGNOSTICS (per dollar spent on options) ---")
    print(diag.to_string())

    grid = run_grid(market, tenors=TENORS, moneyness=MONEYNESS, weights=WEIGHTS, deposit_rate=DEPOSIT)

    sections: list[str] = []
    for currency in ("sgd", "usd"):
        for tenor in TENORS:
            tbl = grid_table(grid, tenor, currency=currency)
            print(f"\n--- MaxDD (length) | {currency.upper()} | {tenor}M calls ---")
            print(tbl.to_string())
            sections.append(_html_table(tbl, f"MaxDD (underwater length) — {currency.upper()} — {tenor}M calls"))

    for tenor in TENORS:
        tbl = metric_table(grid, tenor, "cagr_sgd")
        print(f"\n--- CAGR (SGD) | {tenor}M calls ---")
        print(tbl.to_string())
        sections.append(_html_table(tbl, f"CAGR in SGD — {tenor}M calls"))

    for tenor in TENORS:
        tbl = metric_table(grid, tenor, "terminal_sgd", fmt="{:.2f}x")
        print(f"\n--- Terminal wealth multiple (SGD) | {tenor}M calls ---")
        print(tbl.to_string())
        sections.append(_html_table(tbl, f"Terminal wealth multiple in SGD — {tenor}M calls"))

    for tenor in TENORS:
        tbl = metric_table(grid, tenor, "untradeable_rate")
        print(f"\n--- % months the option was sub-tick / almost certainly unlisted | {tenor}M ---")
        print(tbl.to_string())
        sections.append(_html_table(
            tbl, f"Share of months the modelled option was below one tick — {tenor}M calls",
            "Anything materially above 0% means that cell is not a real trade."))

    eff_sections = []
    for tenor in TENORS:
        tbl = efficiency(grid, market, DEPOSIT, tenor)
        print(f"\n--- vs holding the deposit alone: dCAGR pp / dMaxDD pp (SGD) | {tenor}M calls ---")
        print(tbl.to_string())
        eff_sections.append(_html_table(
            tbl, f"Versus the deposit alone — {tenor}M calls",
            "Each cell is (extra CAGR in pp) / (extra drawdown in pp) against a 100% USD "
            "deposit at 4% viewed in SGD, which returned 3.67% with a -14.4% drawdown."))

    # The conservative case: the two assumptions that flatter the structure most,
    # both moved against it at once.
    cons = run_grid(market, tenors=[12], moneyness=MONEYNESS, weights=WEIGHTS,
                    deposit_rate=0.024, spread_scale=2.0)
    cons_dd = grid_table(cons, 12, currency="sgd")
    cons_cagr = metric_table(cons, 12, "cagr_sgd")
    print("\n--- CONSERVATIVE CASE (deposit 2.4%, double spread) | 12M | MaxDD (length) SGD ---")
    print(cons_dd.to_string())
    print("\n--- CONSERVATIVE CASE | 12M | CAGR SGD ---")
    print(cons_cagr.to_string())
    cons_sections = [
        _html_table(cons_dd, "Conservative case — MaxDD (length), SGD, 12M calls"),
        _html_table(cons_cagr, "Conservative case — CAGR in SGD, 12M calls"),
    ]

    gran = contract_granularity(market)
    print("\n--- CONTRACT GRANULARITY at today's index level ---")
    print(gran.to_string())

    sens = sensitivity(market, weight=0.06, moneyness_pick=0.10)
    print("\n--- SENSITIVITY (10% OTM, 6% call budget) ---")
    print(sens.to_string())

    sens_deep = sensitivity(market, weight=0.06, moneyness_pick=0.30)
    print("\n--- SENSITIVITY (30% OTM, 6% call budget) — where the smile actually bites ---")
    print(sens_deep.to_string())

    out = ensure_dir(REPORTS_DIR) / "spx_call_overlay_grid.html"
    out.write_text(_render(start, end, bench, diag, sens, sens_deep, sections, eff_sections,
                           valid, cons_sections, gran), encoding="utf-8")
    print(f"\nwrote {out}")

    csv = REPORTS_DIR / "spx_call_overlay_grid.csv"
    grid.to_csv(csv, index=False)
    print(f"wrote {csv}")


def _render(start, end, bench, diag, sens, sens_deep, sections, eff_sections,
            valid, cons_sections, gran) -> str:
    css = """
    body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1180px;margin:2rem auto;
         padding:0 1.5rem;line-height:1.55;color:#1a1a1a}
    h1{font-size:1.6rem;border-bottom:2px solid #333;padding-bottom:.4rem}
    h2{margin-top:2.4rem;font-size:1.25rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}
    h3{margin-top:1.6rem;font-size:1rem;color:#333}
    table.grid{border-collapse:collapse;font-size:.82rem;font-variant-numeric:tabular-nums;margin:.4rem 0 1rem}
    table.grid th,table.grid td{border:1px solid #d8d8d8;padding:.32rem .6rem;text-align:right}
    table.grid th{background:#f2f2f2;font-weight:600}
    p.note{color:#666;font-size:.85rem;margin:.2rem 0 .5rem}
    .warn{background:#fff6e5;border-left:4px solid #e0a000;padding:.7rem 1rem;margin:1rem 0}
    ul{margin:.4rem 0}
    """
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>SGD deposit + OTM SPX call overlay — 30y grid</title><style>{css}</style></head><body>
<h1>USD deposit + monthly-rolled OTM S&amp;P 500 calls — SGD investor, {start} to {end}</h1>

<h2>Setup</h2>
<ul>
<li>Reporting currency <b>SGD</b>; all assets held in <b>USD</b>, unhedged.</li>
<li><b>(100 &minus; y)%</b> of wealth in a USD fixed deposit at a flat <b>4%</b> annualised.</li>
<li><b>y%</b> of wealth buys OTM S&amp;P 500 calls struck off spot, rebalanced
    <b>constant-mix at every month-end</b>, so the option budget scales with wealth.</li>
<li>Tenors 1M / 3M / 12M. The 1M leg is held to expiry; the 3M and 12M legs are sold after
    one month at the modelled bid and replaced with a fresh one.</li>
<li>Drawdown length = <b>peak to full recovery</b> in months; a trailing <b>+</b> means the
    drawdown never recovered inside the sample.</li>
</ul>

<div class="warn"><b>These option prices are modelled, not observed.</b> No 30-year history of
traded SPX quotes exists here, so prices come from Black-Scholes on a VIX-anchored ATM term
structure plus a SKEW-driven smile, with a vega-based bid-ask and a minimum-tick floor. The
ATM anchor and the term structure are fitted to real data (below); the OTM-call smile slope
is not, and remains the largest single source of model risk. A flat 4% USD deposit across
1996&ndash;2026 is also an assumption, not history: actual USD short rates averaged roughly
2.4% and were near zero for about a decade, so the deposit leg is materially more generous
than the period really was. Options are priced off the rates that did prevail.</div>

<h2>Does the surface reprice reality?</h2>
<p class="note">CBOE BXM (buy the index, write a 1-month ATM call) and CBOE PUT (cash-secured
1-month ATM put write) are built from actually traded SPX prices. Rebuilding both off this
surface and comparing is the only external check available. PUT is the clean one and pins the
ATM anchor; BXM writes the first strike <i>above</i> the forward and rolls in a settlement
auction, so a residual gap there is expected and is not evidence about the vol level.</p>
{valid.to_html(classes='grid', border=0, escape=False,
               float_format=lambda v: f"{v:.2%}" if abs(v) < 1 else f"{v:.3f}")}

<h2>Benchmarks</h2>
{bench.to_html(classes='grid', border=0, escape=False)}

<h2>Call leg behaviour, per dollar of premium</h2>
<p class="note">Before any position sizing: what one dollar spent on the option leg turned into
one month later, averaged over the sample.</p>
{diag.to_html(classes='grid', border=0, escape=False)}

<h2>Grids</h2>
{''.join(sections)}

<h2>Was it worth it?</h2>
{''.join(eff_sections)}

<h2>Conservative case</h2>
<p class="note">The two assumptions that flatter the structure most, moved against it together:
the deposit pays the 2.4% USD short rates actually averaged rather than a flat 4%, and the
bid-ask is doubled. Only the 12M tenor is shown — the others are already a total loss.</p>
{''.join(cons_sections)}

<h2>Sensitivity — 10% OTM, 6% call budget</h2>
<p class="note">The 3M and especially the 12M legs are sold back to a <i>model</i> mark every month,
so 100% of the 12M leg's monthly P&amp;L is mark-to-model rather than realised at a traded price.
The 1M leg settles at true intrinsic and is the only one whose result is model-free at exit.</p>
{sens.to_html(classes='grid', border=0, escape=False)}

<h2>Sensitivity — 30% OTM, 6% call budget</h2>
<p class="note">At 10% OTM and a one-year tenor the strike sits barely half a standard deviation
out, so the smile hardly matters. Deep out of the money it does — this is where the one
uncalibrated parameter earns its scrutiny.</p>
{sens_deep.to_html(classes='grid', border=0, escape=False)}

<h2>Can you actually trade the grid?</h2>
<p class="note">Priced at today's index level. The backtest allows fractional contracts; a real
account cannot. SPX carries a 100x multiplier, so the minimum viable account is the premium
divided by the call budget. The XSP mini contract is one tenth the size, so divide by ten.</p>
{gran.to_html(classes='grid', border=0, escape=False)}

</body></html>"""


if __name__ == "__main__":
    main()
