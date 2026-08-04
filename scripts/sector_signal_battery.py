"""Sector-signal backtest battery behind docs/sector_signals_playbook.md Part 1.

Diagnostic (same-day sensitivity) and predictive (next-month) studies over the
11 S&P sector ETFs + IGV/SOXX with FRED macro drivers. Prints the tables the
playbook cites; rerun quarterly and refresh the doc (delete the parquet cache
under data/interim/sector_signals/ to refetch).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from alpha_lab.backtest.sector_momentum import (  # noqa: E402
    sector_momentum_signal,
    top_bottom_view_weights,
)
from alpha_lab.data.loaders import fred  # noqa: E402
from alpha_lab.data.loaders import yfinance as yfl  # noqa: E402

CACHE = REPO / "data" / "interim" / "sector_signals"
SECTORS = ["XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
TECH = ["IGV", "SOXX"]
TICKERS = SECTORS + TECH + ["SPY", "HYG", "LQD", "IEF"]
# NB: fredgraph.csv truncates ICE BofA OAS series to ~2y — HYG/LQD is the credit history proxy.
FRED_CODES = ["DGS10", "DGS2", "T10Y2Y", "DTWEXBGS", "DCOILWTICO", "VIXCLS", "DFII10", "T10YIE"]

CYC = ["XLF", "XLI", "XLB", "XLE", "XLY"]
DEF = ["XLP", "XLU", "XLV"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")


def get_prices() -> pd.DataFrame:
    f = CACHE / "px.parquet"
    if f.exists():
        return pd.read_parquet(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    px = yfl.load_prices(TICKERS, start="1999-01-01")
    px.to_parquet(f)
    return px


def get_macro() -> pd.DataFrame:
    f = CACHE / "macro.parquet"
    if f.exists():
        return pd.read_parquet(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    m = fred.load_series(FRED_CODES, start="1999-01-01")
    m.to_parquet(f)
    return m


def tstat(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 3 or x.std(ddof=1) == 0:
        return np.nan
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def uni_beta(y: pd.Series, x: pd.Series) -> tuple[float, float, int]:
    """Univariate OLS beta of y on x with t-stat, pairwise-complete."""
    df = pd.concat([y, x], axis=1).dropna()
    if len(df) < 60:
        return np.nan, np.nan, len(df)
    yv, xv = df.iloc[:, 0].values, df.iloc[:, 1].values
    xd = xv - xv.mean()
    b = (xd @ (yv - yv.mean())) / (xd @ xd)
    resid = yv - yv.mean() - b * xd
    se = np.sqrt((resid @ resid) / (len(df) - 2) / (xd @ xd))
    return b, b / se, len(df)


def main() -> None:
    px = get_prices()
    macro_raw = get_macro()

    rets = px.pct_change()
    rel = rets.drop(columns=["SPY", "HYG", "LQD", "IEF"]).sub(rets["SPY"], axis=0)
    # credit-stress proxy: IG outperforming HY by 1% ~ material HY spread widening
    cred_stress = (rets["LQD"] - rets["HYG"]) * 100

    mlev = macro_raw.reindex(rets.index).ffill()
    shocks = pd.DataFrame({
        "d10y_bp": mlev["DGS10"].diff() * 100,
        "dreal10_bp": mlev["DFII10"].diff() * 100,
        "dcurve_bp": mlev["T10Y2Y"].diff() * 100,
        "dusd_pct": mlev["DTWEXBGS"].pct_change() * 100,
        "doil_pct": mlev["DCOILWTICO"].pct_change() * 100,
        "dvix_pct": mlev["VIXCLS"].pct_change() * 100,
    })
    shocks["dcred_pct"] = cred_stress

    names = SECTORS + TECH
    print("=" * 100)
    print("SECTION 1: SAME-DAY MACRO SENSITIVITY BETAS (diagnostic, sector return relative to SPY)")
    print("beta units: rel-return bp per unit shock (unit: 10bp for rates/curve, 1pct for usd/oil/cred/vix)")
    print("=" * 100)
    for label, since in [("full sample", None), ("last 5y", rets.index[-1] - pd.DateOffset(years=5))]:
        rows = {}
        for sec in names:
            y = rel[sec] if since is None else rel[sec].loc[since:]
            row = {}
            for sh, unit in [("d10y_bp", 10), ("dreal10_bp", 10), ("dcurve_bp", 10),
                             ("dusd_pct", 1), ("doil_pct", 1), ("dcred_pct", 1), ("dvix_pct", 1)]:
                x = shocks[sh] if since is None else shocks[sh].loc[since:]
                b, t, n = uni_beta(y * 1e4, x)  # y in bp
                row[sh] = b * unit
                row[sh + "_t"] = t
            rows[sec] = row
        out = pd.DataFrame(rows).T
        print(f"\n--- {label} ---")
        print(out[[c for c in out.columns if not c.endswith("_t")]].round(1))
        print("(t-stats)")
        print(out[[c for c in out.columns if c.endswith("_t")]].round(1))

    spread = rets["IGV"] - rets["SOXX"]
    print("\n--- IGV-minus-SOXX daily spread sensitivities (full sample, bp per unit shock) ---")
    for sh, unit in [("d10y_bp", 10), ("dreal10_bp", 10), ("dcred_pct", 1), ("dusd_pct", 1), ("dvix_pct", 1)]:
        b, t, n = uni_beta(spread * 1e4, shocks[sh])
        print(f"  {sh:12s}: beta={b * unit:7.1f} bp  t={t:5.1f}  n={n}")

    print("\n" + "=" * 100)
    print("SECTION 2: SHOCK-DAY CONDITIONAL MOVES (same-day, rel to SPY, mean bp | t-stat)")
    print("=" * 100)
    events = {
        "10y +10bp or more": shocks["d10y_bp"] >= 10,
        "10y -10bp or less": shocks["d10y_bp"] <= -10,
        "oil +3% or more": shocks["doil_pct"] >= 3,
        "oil -3% or less": shocks["doil_pct"] <= -3,
        "USD +0.5% or more": shocks["dusd_pct"] >= 0.5,
        "credit stress >=0.5% (LQD-HYG)": shocks["dcred_pct"] >= 0.5,
        "VIX +15% or more": shocks["dvix_pct"] >= 15,
    }
    for ev, mask in events.items():
        sub = rel.loc[mask.fillna(False)] * 1e4
        means = sub.mean()
        ts = sub.apply(tstat)
        top = means.reindex(names).sort_values()
        line = ", ".join(f"{k}:{v:+.0f}({ts[k]:.1f})" for k, v in pd.concat([top.head(3), top.tail(3)]).items())
        print(f"{ev:30s} n={int(mask.sum()):4d}  worst3/best3: {line}")

    for ev in ["10y +10bp or more", "credit stress >=0.5% (LQD-HYG)"]:
        sub = rel.loc[events[ev].fillna(False)] * 1e4
        print(f"\nFull table - {ev} (mean bp, t):")
        print(pd.DataFrame({"mean_bp": sub.mean(), "t": sub.apply(tstat)}).reindex(names).round(1).T)

    print("\n" + "=" * 100)
    print("SECTION 3: MONTHLY PREDICTIVE CHECKS (signal at month-end t, return month t+1)")
    print("=" * 100)
    mpx = px.resample("ME").last()
    mret = mpx.pct_change()
    mrel = mret.drop(columns=["SPY", "HYG", "LQD", "IEF"]).sub(mret["SPY"], axis=0)
    mlev_m = mlev.resample("ME").last()

    sig = sector_momentum_signal(px[SECTORS])
    w = top_bottom_view_weights(sig, top_n=3, bottom_n=3)
    port = (w.shift(1) * mret[SECTORS]).sum(axis=1).dropna()
    port = port[sig.dropna(how="all").index.min():]
    print(f"\n3a) Sector momentum 12-1, L3/S3 monthly: ann={port.mean() * 12:+.1%}  "
          f"Sharpe={port.mean() / port.std() * np.sqrt(12):.2f}  hit={(port > 0).mean():.0%}  n={len(port)}")
    for cut in ["2010-01-01", "2018-01-01"]:
        p2 = port.loc[cut:]
        print(f"    since {cut[:4]}: ann={p2.mean() * 12:+.1%}  Sharpe={p2.mean() / p2.std() * np.sqrt(12):.2f}")

    wrev = top_bottom_view_weights(-mrel[SECTORS], top_n=3, bottom_n=3)
    prev_ = (wrev.shift(1) * mrel[SECTORS]).sum(axis=1).dropna()
    print(f"3b) 1M reversal (long worst3, short best3): ann={prev_.mean() * 12:+.1%}  "
          f"Sharpe={prev_.mean() / prev_.std() * np.sqrt(12):.2f}  n={len(prev_)}")

    above = (px[SECTORS] > px[SECTORS].rolling(200).mean()).resample("ME").last()
    nxt = mret[SECTORS].shift(-1)
    ab = nxt[above].stack().dropna()
    be = nxt[~above].stack().dropna()
    print(f"3c) 200dma: next-month TOTAL ret above={ab.mean():+.2%}/mo (n={len(ab)})  "
          f"below={be.mean():+.2%}/mo (n={len(be)}) | vol above={ab.std():.2%} below={be.std():.2%}")

    def cond(sig_series: pd.Series, target: pd.Series, name: str) -> None:
        df = pd.concat([sig_series.rename("s"), target.shift(-1).rename("y")], axis=1).dropna()
        up, dn = df.loc[df["s"] > 0, "y"], df.loc[df["s"] <= 0, "y"]
        print(f"{name:55s} up: {up.mean():+.2%}/mo (n={len(up)},t={tstat(up):.1f}) | "
              f"down: {dn.mean():+.2%}/mo (n={len(dn)},t={tstat(dn):.1f})")

    print("\n3d) Sign-conditioned next-month RELATIVE returns:")
    cond(mlev_m["DCOILWTICO"].pct_change(3), mrel["XLE"], "oil 3M mom>0 -> XLE rel next month")
    cond(mlev_m["T10Y2Y"].diff(3), mrel["XLF"], "2s10s steepened over 3M -> XLF rel next month")
    cond(mlev_m["DGS10"].diff(1), mrel["XLU"], "10y up over 1M -> XLU rel next month")
    cond(mlev_m["DGS10"].diff(1), mrel["XLRE"], "10y up over 1M -> XLRE rel next month")
    cond(mlev_m["DGS10"].diff(1), mrel["XLF"], "10y up over 1M -> XLF rel next month")
    cond(mlev_m["DTWEXBGS"].pct_change(3), mrel["XLB"], "USD 3M up -> XLB rel next month")
    cyc_def = mrel[CYC].mean(axis=1) - mrel[DEF].mean(axis=1)
    mcred = mret["HYG"] - mret["LQD"]  # positive = credit risk-on month
    cond(mcred, cyc_def, "credit risk-on last month (HYG>LQD) -> cyc-minus-def")
    cond(mcred.rolling(3).sum(), cyc_def, "credit risk-on last 3M (HYG>LQD) -> cyc-minus-def")
    cond(mlev_m["DCOILWTICO"].pct_change(3), mrel["XLY"], "oil 3M mom>0 -> XLY rel next month (consumer drag)")

    print("\n3e) VIX month-end regime -> next-month defensives-minus-cyclicals (rel basket):")
    vix = mlev_m["VIXCLS"]
    dm = -cyc_def
    for lo, hi, lab in [(0, 15, "VIX<15"), (15, 25, "15-25"), (25, 99, "VIX>25")]:
        y = dm.shift(-1)[(vix >= lo) & (vix < hi)].dropna()
        print(f"   {lab:7s}: def-minus-cyc next month {y.mean():+.2%}/mo  (n={len(y)}, t={tstat(y):.1f})")

    print("\n" + "=" * 100)
    print("SECTION 4: SEASONALITY (mean monthly rel return by calendar month, full sample; only |t|>=1.7 shown)")
    print("=" * 100)
    for sec in names:
        s = mrel[sec].dropna()
        g = s.groupby(s.index.month)
        mm, tt = g.mean(), g.apply(tstat)
        sig_m = [(m, mm[m], tt[m]) for m in mm.index if abs(tt[m]) >= 1.7]
        if sig_m:
            print(f"{sec:5s}: " + ", ".join(f"M{m:02d}:{v:+.1%}(t={t:.1f})" for m, v, t in sig_m))

    print("\n" + "=" * 100)
    print("SECTION 5: IGV vs SOXX SPREAD")
    print("=" * 100)
    msp = mret["IGV"] - mret["SOXX"]
    print(f"monthly spread: mean={msp.mean():+.2%} vol={msp.std():.2%} | mean |spread|={msp.abs().mean():.2%}/mo")
    print(f"daily corr(IGV,SOXX) full={rets['IGV'].corr(rets['SOXX']):.2f}  "
          f"last2y={rets['IGV'].tail(500).corr(rets['SOXX'].tail(500)):.2f}")
    ratio_m = (px["IGV"] / px["SOXX"]).resample("ME").last()
    cond(ratio_m.pct_change(3), msp, "IGV/SOXX ratio 3M mom>0 -> spread next month")
    cond(mlev_m["DGS10"].diff(1), msp, "10y up over 1M -> IGV-SOXX next month")
    cond(mret["HYG"] - mret["LQD"], msp, "credit risk-on last month -> IGV-SOXX next month")
    g = msp.dropna().groupby(msp.dropna().index.month)
    print("spread by calendar month (mean, t):")
    print(pd.DataFrame({"mean": g.mean(), "t": g.apply(tstat)}).T.round(3))
    soxx_rel3 = (px["SOXX"] / px["SPY"]).resample("ME").last().pct_change(3)
    cond(soxx_rel3, mret["SPY"], "SOXX 3M rel strength>0 -> SPY next month (semis lead?)")

    print("\nDone.")


if __name__ == "__main__":
    main()
