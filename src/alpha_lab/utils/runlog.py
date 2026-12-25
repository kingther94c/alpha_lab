"""Append-only log of research runs, so a study can count what it tried.

Every configuration a study evaluates is one line in ``data/results/runs.jsonl``. The
number of distinct configurations is the honest trial count for a deflated Sharpe
ratio, instead of one remembered by hand. Same pattern as the PM-holdout audit log.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_lab.utils.paths import RESULTS_DIR, ensure_dir

COLUMNS = ["ts", "study", "name", "config_id", "params", "metrics", "snapshot"]


def runs_path() -> Path:
    """Path to the append-only run log (JSONL)."""
    return RESULTS_DIR / "runs.jsonl"


def _plain(x):
    """``x`` in plain JSON types, so the same value logs (and hashes) the same whatever its type:
    ``21``, ``21.0`` and ``np.int64(21)`` are one configuration; arrays are written out in full."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.ndarray, np.generic, pd.Series, pd.Index)):
        return _plain(x.tolist())
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def log_run(
    study: str, name: str, *, params: dict, metrics: dict, snapshot: str | None = None
) -> dict:
    """Record one evaluated configuration. Returns the stored record.

    ``config_id`` is a hash of ``name`` and ``params``: rerunning the same configuration
    appends another line but does not add a trial.
    """
    params, metrics = _plain(params), _plain(metrics)
    config = json.dumps({"name": name, "params": params}, sort_keys=True, default=str)
    record = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "study": study,
        "name": name,
        "config_id": hashlib.sha1(config.encode()).hexdigest()[:10],
        "params": params,
        "metrics": metrics,
        "snapshot": snapshot,
    }
    ensure_dir(runs_path().parent)
    with runs_path().open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return record


def read_runs(study: str | None = None, *, latest_only: bool = True) -> pd.DataFrame:
    """The run log as a frame, optionally for one study.

    With ``latest_only`` (default) each configuration appears once, at its most recent
    run — so ``len(read_runs(study))`` is the number of trials.
    """
    path = runs_path()
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    lines = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    runs = pd.DataFrame(lines, columns=COLUMNS)
    if study is not None:
        runs = runs[runs["study"] == study]
    if latest_only:
        runs = runs.drop_duplicates(["study", "config_id"], keep="last")
    return runs.reset_index(drop=True)
