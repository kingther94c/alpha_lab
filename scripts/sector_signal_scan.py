"""Daily Tier-1 sector-signal scan for docs/sector_signals_playbook.md Part 7.

Pulls ~3y of free daily data (yfinance + FRED) and prints the mechanical
readings the daily cowork brief interprets: macro shock decomposition with
threshold flags, sector relative ranks, the two grade-A dials (SOXX/SPY and
the IGV/SOXX rate-trend lean), VIX term-structure state, breadth, dispersion,
volume anomalies, and calendar-window flags. Signal IDs refer to the playbook.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from alpha_lab.data.loaders import fred  # noqa: E402
from alpha_lab.data.loaders import yfinance as yfl  # noqa: E402

SECTORS = ["XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
TECH = ["IGV", "SOXX"]
EXTRA = ["SPY", "RSP", "HYG", "LQD", "^VIX", "^VIX3M"]
FRED_CODES = ["DGS10", "DFII10", "T10Y2Y", "DTWEXBGS", "DCOILWTICO"]

# Playbook section 1.4 - seasonality cells that survived |t|>=1.7 (month -> notes)
SEASONAL = {
    1: "XLC +2.5%", 2: "XLB +1.6%; SOXX +2.2%; IGV-SOXX -2.9% (semis beat software)",
    5: "SOXX +3.6%; IGV-SOXX -2.1%", 9: "XLRE -1.7%; XLB -1.2%",
    10: "IGV +2.1%", 11: "XLI +1.1%; XLB +1.2%; SOXX +2.4%; XLU -1.6%",
}


def flag(cond: bool) -> str:
    return "  <-- FLAG" if cond else ""


def main() -> None:
    start = (pd.Timestamp.today() - pd.DateOffset(years=3)).strftime("%Y-%m-%d")
    px = yfl.load_prices(SECTORS + TECH + EXTRA, start=start)
    # drop in-progress/partial rows (live session prints NaN for slow tickers)
    eq = SECTORS + TECH + ["SPY", "RSP", "HYG", "LQD"]
    px = px[px[eq].notna().all(axis=1)]
    px[["^VIX", "^VIX3M"]] = px[["^VIX", "^VIX3M"]].ffill()
    macro = fred.load_series(FRED_CODES, start=start).reindex(px.index).ffill()

    rets = px.pct_change()
    rel = rets[SECTORS + TECH].sub(rets["SPY"], axis=0)
    asof = px.index[-1].date()
    print(f"SECTOR SIGNAL SCAN - data through {asof}")

    print("\n[1] MACRO SHOCKS (M-01/02/03/06/07/11; map to playbook 1.1/1.2 on flags)")
    d10 = macro["DGS10"].diff() * 100
    dreal = macro["DFII10"].diff() * 100
    dcurve = macro["T10Y2Y"].diff() * 100
    dusd = macro["DTWEXBGS"].pct_change() * 100
    doil = macro["DCOILWTICO"].pct_change() * 100
    dcred = (rets["LQD"] - rets["HYG"]) * 100
    dvix = px["^VIX"].pct_change() * 100
    for name, s, th1, th20 in [
        ("d10y bp", d10, 10, 40), ("dreal10 bp", dreal, 10, 40), ("d2s10s bp", dcurve, 8, 30),
        ("dUSD %", dusd, 0.5, 2), ("doil %", doil, 3, 15), ("credit stress % (LQD-HYG)", dcred, 0.5, 2),
        ("dVIX %", dvix, 15, 40),
    ]:
        v1, v5, v20 = s.iloc[-1], s.iloc[-5:].sum(), s.iloc[-20:].sum()
        print(f"  {name:26s} 1d={v1:+7.2f}  5d={v5:+7.2f}  20d={v20:+7.2f}"
              f"{flag(abs(v1) >= th1 or abs(v20) >= th20)}")

    print("\n[2] SECTOR REL-TO-SPY (1d bp / 20d %) + 12-1 momentum rank (T-01 context)")
    m121 = px[SECTORS + TECH].shift(21) / px[SECTORS + TECH].shift(252) - 1
    rank = m121.iloc[-1].rank(ascending=False)
    order = rel.iloc[-1].sort_values(ascending=False)
    for k in order.index:
        print(f"  {k:5s} 1d={rel[k].iloc[-1] * 1e4:+6.0f}bp  20d={rel[k].iloc[-20:].sum():+7.2%}"
              f"  mom12-1 rank={int(rank[k]):2d}")

    print("\n[3] DIAL: SOXX/SPY relative strength (T-13, grade A)")
    rr = px["SOXX"] / px["SPY"]
    rel3m = rr.iloc[-1] / rr.iloc[-63] - 1
    above50, above200 = rr.iloc[-1] > rr.rolling(50).mean().iloc[-1], rr.iloc[-1] > rr.rolling(200).mean().iloc[-1]
    div = (px["SPY"].iloc[-1] >= px["SPY"].iloc[-20:].max() * 0.999) and (rr.iloc[-1] < rr.iloc[-20:].max() * 0.99)
    print(f"  3M rel strength={rel3m:+.2%} ({'RISK-ON' if rel3m > 0 else 'RISK-OFF'} lean)"
          f" | ratio >50dma={above50} >200dma={above200} | SPY-high-without-ratio-high divergence={div}{flag(div)}")

    print("\n[4] DIAL: IGV vs SOXX (T-14/X-08/X-10; A- = rate-trend lean)")
    ratio = px["IGV"] / px["SOXX"]
    z20 = (ratio.iloc[-1] - ratio.rolling(756, min_periods=252).mean().iloc[-1]) / ratio.rolling(756, min_periods=252).std().iloc[-1]
    d10_1m = macro["DGS10"].iloc[-1] - macro["DGS10"].iloc[-21]
    lean = "SOXX over IGV (rates rose past month)" if d10_1m > 0 else "IGV over SOXX (rates fell past month)"
    print(f"  ratio >50dma={ratio.iloc[-1] > ratio.rolling(50).mean().iloc[-1]}"
          f" >200dma={ratio.iloc[-1] > ratio.rolling(200).mean().iloc[-1]} | 3y z={z20:+.1f}{flag(abs(z20) > 2)}")
    print(f"  d10y over 1M = {d10_1m * 100:+.0f}bp -> next-month lean: {lean}")
    print(f"  60d corr(IGV,SOXX) = {rets['IGV'].iloc[-60:].corr(rets['SOXX'].iloc[-60:]):.2f}")

    print("\n[5] VIX STATE (T-10/T-11)")
    vix, vix3m = px["^VIX"].iloc[-1], px["^VIX3M"].iloc[-1]
    ratio_v = vix / vix3m
    pctl = (px["^VIX"].iloc[-252:] < vix).mean()
    prev_inv = (px["^VIX"].iloc[-10:-1] / px["^VIX3M"].iloc[-10:-1] > 1).any()
    state = "INVERTED (panic)" if ratio_v > 1 else ("RESOLVED (re-risk trigger, T-11)" if prev_inv else "contango (normal)")
    print(f"  VIX={vix:.1f} (1y pctile {pctl:.0%}) | VIX/VIX3M={ratio_v:.2f} -> {state}{flag(ratio_v > 1 or (prev_inv and ratio_v <= 1))}")

    print("\n[6] BREADTH & DISPERSION (T-04/T-12/T-17)")
    above = (px[SECTORS].iloc[-1] > px[SECTORS].rolling(200).mean().iloc[-1]).sum()
    rsp = px["RSP"] / px["SPY"]
    disp = rel[SECTORS].iloc[-21:].sum().std()
    disp_hist = rel[SECTORS].rolling(21).sum().dropna().std(axis=1)
    corr = rets[SECTORS].iloc[-63:].corr().values
    mean_corr = corr[np.triu_indices_from(corr, 1)].mean()
    print(f"  sectors above 200dma: {int(above)}/11{flag(above <= 3 or above >= 9)}"
          f" | RSP/SPY >50dma={rsp.iloc[-1] > rsp.rolling(50).mean().iloc[-1]}")
    print(f"  21d cross-sector dispersion={disp:.2%} (3y pctile {(disp_hist < disp).mean():.0%})"
          f" | mean pairwise 63d corr={mean_corr:.2f}  -> rotation-regime multiplier ~{(disp_hist < disp).mean():.1f}")

    print("\n[7] VOLUME ANOMALIES (F-14): z>3 only")
    raw = __import__("yfinance").download(SECTORS + TECH, start=start, auto_adjust=True, progress=False)["Volume"]
    raw = raw.reindex(px.index).dropna(how="any")  # last complete session only
    vz = (raw.iloc[-1] - raw.rolling(60).mean().iloc[-1]) / raw.rolling(60).std().iloc[-1]
    hits = vz[vz > 3]
    if hits.empty:
        print("  none")
    for k, v in hits.items():
        print(f"  {k}: volume z={v:.1f} on a {rel[k].iloc[-1] * 1e4:+.0f}bp rel day")

    print("\n[8] CALENDAR FLAGS (T-05/06/07/08/18 + Tier-2 reminders)")
    today = pd.Timestamp.today()
    bdays = pd.bdate_range(today - pd.DateOffset(days=45), today + pd.DateOffset(days=45))
    month_end = max(d for d in bdays if d.month == today.month)
    tom = [d for d in bdays if d >= month_end][:1] + [d for d in bdays if d > month_end][:3]
    in_tom = any(d.date() == today.date() for d in tom)
    qtr_end = today.month in (3, 6, 9, 12) and (month_end - today).days <= 7
    print(f"  turn-of-month window: {in_tom} | quarter-end rebalance week (T-18): {qtr_end}")
    print(f"  seasonal cells this month (1.4): {SEASONAL.get(today.month, 'none significant')}")
    print(f"  Halloween regime (T-05): {'Nov-Apr risk-on half' if today.month in (11, 12, 1, 2, 3, 4) else 'May-Oct defensive half'}")
    print("  Tier-2: check econ calendar (E-01/E-02), and date-gated items per playbook 7.1")

    print("\nDone. Interpret via docs/sector_signals_playbook.md (Part 7.2 template).")


if __name__ == "__main__":
    main()
