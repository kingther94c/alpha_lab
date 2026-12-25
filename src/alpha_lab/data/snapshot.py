"""Dated, write-once copies of vendor data, so a study reruns on the data it was run on.

Free vendors revise history: Yahoo re-adjusts every past close on each dividend (and its
adjusted prices differ in the seventh digit depending on the window requested), FRED
restates. A loader called with ``snapshot="2026-12-25"`` reads each series from
``data/raw/snapshots/2026-12-25/<source>/<key>.parquet``. On a miss it fetches the
series' **full** history, stores it once and logs the fetch to the snapshot's
``manifest.jsonl``; from then on that series is read from disk and never re-downloaded.

A snapshot is never overwritten. To refresh the data, use a new name — by convention
the date of the pull — and name the snapshot a study used in its decision record.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from alpha_lab.utils.cache import read_parquet, write_parquet
from alpha_lab.utils.paths import RAW_DIR

SNAPSHOT_ROOT: Path = RAW_DIR / "snapshots"


def _root(snapshot: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", snapshot):
        raise ValueError(f"snapshot name must be a plain folder name, got {snapshot!r}")
    return SNAPSHOT_ROOT / snapshot


def _path(snapshot: str, source: str, key: str) -> Path:
    return _root(snapshot) / source / f"{quote(key, safe='=^')}.parquet"


def read(snapshot: str, source: str, key: str) -> pd.DataFrame | None:
    """The stored frame for ``key``, or ``None`` if this snapshot does not hold it yet."""
    path = _path(snapshot, source, key)
    return read_parquet(path) if path.exists() else None


def write(snapshot: str, source: str, key: str, df: pd.DataFrame) -> pd.DataFrame:
    """Store ``df`` under ``key`` (once) and log it; returns the frame as read back.

    Returning the round-tripped frame makes the run that fetched the data and every
    later run that reads it see exactly the same values and dtypes.
    """
    path = _path(snapshot, source, key)
    if path.exists():
        raise FileExistsError(f"{path} already exists; snapshots are write-once")
    if df.empty:
        raise ValueError(f"{source} returned no data for {key!r}; nothing stored in {snapshot!r}")
    # Complete file or no file: an interrupted write must not leave a truncated series behind for good.
    tmp = path.with_suffix(".tmp")
    write_parquet(df, tmp)
    tmp.replace(path)
    entry = {
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "key": key,
        "rows": len(df),
        "first": str(df.index.min()),
        "last": str(df.index.max()),
    }
    with (_root(snapshot) / "manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return read_parquet(path)


def manifest(snapshot: str) -> pd.DataFrame:
    """What a snapshot holds and when each series was fetched (one row per series)."""
    path = _root(snapshot) / "manifest.jsonl"
    if not path.exists():
        return pd.DataFrame(columns=["fetched_at", "source", "key", "rows", "first", "last"])
    return pd.DataFrame([json.loads(line) for line in path.read_text("utf-8").splitlines()])
