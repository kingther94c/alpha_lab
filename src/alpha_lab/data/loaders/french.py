"""Kenneth French data library: daily US factor and portfolio returns.

Academic portfolios built from CRSP and Compustat: gross of trading costs and fees, and revised with every
CRSP release. Good for asking whether an effect existed; not what an investor would have earned.
"""

from __future__ import annotations

import io
import zipfile

import httpx
import pandas as pd

from alpha_lab.data import snapshot as snap

_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"


def load_french_daily(name: str, *, end: str, snapshot: str, timeout: float = 60.0) -> pd.DataFrame:
    """First table of a daily file (value-weighted for portfolios), as decimal returns before ``end`` (exclusive).

    ``name`` is the file name without ``_CSV.zip``, e.g. ``"F-F_Research_Data_Factors_daily"``. Read from the named
    snapshot, downloaded on first use.
    """
    frame = snap.read(snapshot, "french", name)
    if frame is None:
        resp = httpx.get(_URL.format(name=name), timeout=timeout)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
            text = archive.read(archive.namelist()[0]).decode("latin-1")
        frame = snap.write(snapshot, "french", name, _first_table(text))
    return frame.loc[frame.index < pd.Timestamp(end)]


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
