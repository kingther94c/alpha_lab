"""Walk-forward fitting: the only way a forecast panel is produced.

Every prediction comes from a model fit on earlier data only. The loop here replaces
the per-notebook copies (``walk_forward_predict`` / ``wf_predict``) and adds the purge
they lacked: without it, a label ``h`` bars long at the end of a training fold is built
from returns inside the validation block.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def walk_forward_predict(
    X: pd.DataFrame,
    y: pd.Series,
    make_model: Callable[[], object],
    splitter,
    *,
    purge: int = 0,
    min_train: int = 1,
    proba: bool = False,
) -> pd.Series:
    """Out-of-sample predictions of ``y`` from ``X``, refit fold by fold.

    Parameters
    ----------
    X : features known at decision time. Indexed by a ``DatetimeIndex``, or by a
        ``(time, asset)`` MultiIndex to fit one pooled model across assets.
    y : the label, indexed like ``X``.
    make_model : returns a new unfitted sklearn-style estimator. Put scaling inside it
        (a ``Pipeline``), so it is fit on each training fold only.
    splitter : yields train / val blocks of decision times, e.g.
        :class:`alpha_lab.ml.cv.WalkForwardSplit`.
    purge : decision times dropped from the end of each training fold. Set it to the
        label horizon in bars.
    min_train : skip a fold with fewer usable training rows than this.
    proba : predict the probability of class 1 instead of calling ``predict``.

    Returns
    -------
    Series indexed like ``X``; NaN where no out-of-sample prediction exists. Rows with
    a missing feature are never predicted, and never trained on if the label is
    missing too. For a pooled panel, ``.unstack()`` gives the wide forecast panel.
    """
    times = pd.DatetimeIndex(X.index.get_level_values(0))
    usable = X.notna().all(axis=1).to_numpy()
    labelled = usable & y.reindex(X.index).notna().to_numpy()
    preds = np.full(len(X), np.nan)

    for split in splitter.split(pd.DatetimeIndex(times.unique())):
        train_times = split.train[: len(split.train) - purge] if purge else split.train
        train = times.isin(train_times) & labelled
        val = times.isin(split.val) & usable
        if train.sum() < min_train or not val.any():
            continue
        model = make_model()
        model.fit(X[train], y.reindex(X.index)[train])
        preds[val] = model.predict_proba(X[val])[:, 1] if proba else model.predict(X[val])
    return pd.Series(preds, index=X.index, name=y.name)
