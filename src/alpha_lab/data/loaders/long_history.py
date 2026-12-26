"""Long histories from public research files: Bundesbank gold, AQR commodity futures, World Bank gold, Shiller valuation.

Free downloads, stored through a snapshot. ``end`` is always exclusive.
"""

from __future__ import annotations

import io

import httpx
import pandas as pd

from alpha_lab.data import snapshot as snap

_BUNDESBANK = "https://api.statistiken.bundesbank.de/rest/download/{key}?format=csv&lang=en"
_AQR = "https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/Commodities-for-the-Long-Run-Index-Level-Data-Monthly.xlsx"
_PINK_SHEET = "https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/CMO-Historical-Data-Monthly.xlsx"
_SHILLER = "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls"
GRAMS_PER_OUNCE = 31.1034768


def _get(url: str) -> bytes:
    resp = httpx.get(url, timeout=60.0, follow_redirects=True)
    resp.raise_for_status()
    return resp.content


def _bundesbank_table(text: str) -> pd.DataFrame:
    """Dated rows of a Bundesbank CSV; the lines above them describe the series, and "." marks no value."""
    rows = pd.read_csv(io.StringIO(text), header=None, names=["Date", "value", "flag"])
    rows = rows[rows["Date"].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}")]
    value = pd.to_numeric(rows["value"], errors="coerce")
    return pd.DataFrame({"value": value.to_numpy()}, index=pd.DatetimeIndex(rows["Date"], name="Date")).dropna()


def load_bundesbank_daily(key: str, *, end: str, snapshot: str) -> pd.Series:
    """One daily Bundesbank series, e.g. ``"BBEX3/D.USD.DEM.AA.AC.000"``."""
    frame = snap.read(snapshot, "bundesbank", key)
    if frame is None:
        frame = snap.write(snapshot, "bundesbank", key, _bundesbank_table(_get(_BUNDESBANK.format(key=key)).decode("utf-8-sig")))
    return frame.loc[frame.index < pd.Timestamp(end), "value"]


def load_frankfurt_gold(*, end: str, snapshot: str) -> pd.Series:
    """Dollar gold price per ounce, daily from 1968-06 to 1998: the Frankfurt fixing in marks at that day's fixing of the dollar."""
    marks_per_kg = load_bundesbank_daily("BBEX3/D.XAU.DEM.EA.AC.C01", end=end, snapshot=snapshot)
    marks_per_dollar = load_bundesbank_daily("BBEX3/D.USD.DEM.AA.AC.000", end=end, snapshot=snapshot)
    return (marks_per_kg / marks_per_dollar * GRAMS_PER_OUNCE / 1000).dropna().rename("gold")


def load_aqr_commodities(*, end: str, snapshot: str) -> pd.Series:
    """Monthly excess return of an equal-weight commodity futures portfolio since 1877, gross of costs.

    From Levine, Ooi, Richardson and Sasseville, "Commodities for the Long Run". Month-end prices, roll yield included.
    """
    frame = snap.read(snapshot, "aqr", "commodities")
    if frame is None:
        raw = pd.read_excel(io.BytesIO(_get(_AQR)), sheet_name=0, header=10, index_col=0, engine="calamine")
        raw = raw[["Excess return of equal-weight commodities portfolio"]].set_axis(["excess"], axis=1).dropna().astype(float)
        raw.index = pd.DatetimeIndex(pd.to_datetime(raw.index), name="Date")
        frame = snap.write(snapshot, "aqr", "commodities", raw)
    return frame.loc[frame.index < pd.Timestamp(end), "excess"]


def load_world_bank_gold(*, end: str, snapshot: str) -> pd.Series:
    """Monthly *average* dollar gold price since 1960, stamped month-end. Averages look smoother than prices: for gaps only."""
    frame = snap.read(snapshot, "worldbank", "gold")
    if frame is None:
        raw = pd.read_excel(io.BytesIO(_get(_PINK_SHEET)), sheet_name="Monthly Prices", header=4, index_col=0, engine="calamine").iloc[1:]
        months = pd.PeriodIndex(raw.index.astype(str).str.replace("M", "-"), freq="M")
        gold = pd.DataFrame({"gold": raw["Gold"].astype(float).to_numpy()}, index=months.to_timestamp(how="end").normalize())
        frame = snap.write(snapshot, "worldbank", "gold", gold.rename_axis("Date"))
    return frame.loc[frame.index < pd.Timestamp(end), "gold"]


def load_shiller_earnings_yield(*, end: str, snapshot: str) -> pd.Series:
    """Real ten-year average earnings over the real S&P 500 price (1 / CAPE), stamped month-end.

    The earnings are lagged six months, because a quarter's reports arrive later than the file dates them.
    """
    frame = snap.read(snapshot, "shiller", "earnings_yield")
    if frame is None:
        raw = pd.read_excel(io.BytesIO(_get(_SHILLER)), sheet_name="Data", header=None, engine="calamine").iloc[8:]
        year_month = pd.to_numeric(raw[0], errors="coerce")
        raw = raw[year_month.notna()]
        year_month = year_month.dropna()
        month = ((year_month % 1) * 100).round().astype(int)
        dates = pd.to_datetime({"year": year_month.astype(int), "month": month, "day": 1}) + pd.offsets.MonthEnd(0)
        real_price, average_earnings = (pd.to_numeric(raw[c], errors="coerce").to_numpy() for c in (7, 10))
        table = pd.DataFrame({"price": real_price, "earnings": average_earnings}, index=pd.DatetimeIndex(dates, name="Date"))
        table["yield"] = table["earnings"].shift(6) / table["price"]
        frame = snap.write(snapshot, "shiller", "earnings_yield", table[["yield"]].dropna())
    return frame.loc[frame.index < pd.Timestamp(end), "yield"]
