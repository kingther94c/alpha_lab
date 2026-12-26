"""Kenneth French data library: US factor and portfolio returns (daily), foreign markets (monthly).

Academic portfolios built from CRSP and Compustat: gross of trading costs and fees, and revised with every
CRSP release. Good for asking whether an effect existed; not what an investor would have earned.
"""

from __future__ import annotations

import io
import zipfile

import httpx
import pandas as pd

from alpha_lab.data import snapshot as snap

_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{file}.zip"


def load_french_daily(name: str, *, end: str, snapshot: str, timeout: float = 60.0) -> pd.DataFrame:
    """First table of a daily file (value-weighted for portfolios), as decimal returns before ``end`` (exclusive).

    ``name`` is the file name without ``_CSV.zip``, e.g. ``"F-F_Research_Data_Factors_daily"``. Read from the named
    snapshot, downloaded on first use.
    """
    frame = snap.read(snapshot, "french", name)
    if frame is None:
        with _download(f"{name}_CSV", timeout) as archive:
            text = archive.read(archive.namelist()[0]).decode("latin-1")
        frame = snap.write(snapshot, "french", name, _first_table(text))
    return frame.loc[frame.index < pd.Timestamp(end)]


def load_french_international(member: str, *, end: str, snapshot: str, timeout: float = 60.0) -> pd.Series:
    """Monthly dollar market return of a region or country since 1975, stamped with the calendar month-end.

    ``member`` is a file in the international archives, e.g. ``"Ind_Eur_With_UK"`` or ``"Japan"``.
    """
    frame = snap.read(snapshot, "french", member)
    if frame is None:
        archive_name = "F-F_International_Indices" if member.startswith("Ind_") else "F-F_International_Countries"
        with _download(archive_name, timeout) as archive:
            text = archive.read(f"{member}.Dat").decode("latin-1")
        frame = snap.write(snapshot, "french", member, _first_market_column(text).to_frame("market"))
    return frame.loc[frame.index < pd.Timestamp(end), "market"]


def _download(file: str, timeout: float) -> zipfile.ZipFile:
    resp = httpx.get(_URL.format(file=file), timeout=timeout)
    resp.raise_for_status()
    return zipfile.ZipFile(io.BytesIO(resp.content))


def _first_market_column(text: str) -> pd.Series:
    """The ``Mkt`` column of the first monthly table (value-weighted dollar returns), as decimals."""
    out: dict[pd.Timestamp, float] = {}
    for fields in (line.split() for line in text.splitlines()):
        if fields and len(fields[0]) == 6 and fields[0].isdigit():
            out[pd.Timestamp(f"{fields[0][:4]}-{fields[0][4:]}-01") + pd.offsets.MonthEnd(0)] = float(fields[1])
        elif out:
            break
    series = pd.Series(out).rename_axis("Date")
    return series.where(series > -99).dropna() / 100.0


def _first_table(text: str) -> pd.DataFrame:
    """Parse the first block of daily rows. Files hold several tables; each starts with a header row."""
    lines = text.splitlines()

    def is_row(line: str) -> bool:
        first = line.split(",")[0].strip()
        return len(first) == 8 and first.isdigit()

    start = next(i for i, line in enumerate(lines) if is_row(line))
    stop = next((i for i in range(start, len(lines)) if not is_row(lines[i])), len(lines))
    columns = [c.strip() for c in lines[start - 1].split(",")[1:]]
    rows = pd.read_csv(io.StringIO("\n".join(lines[start:stop])), header=None, index_col=0, skipinitialspace=True)
    out = rows.set_axis(columns, axis=1).astype(float)
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index.astype(str), format="%Y%m%d"), name="Date")
    return out.where(out > -99) / 100.0
