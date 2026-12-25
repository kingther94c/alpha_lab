"""ML for forecasting.

- ``cv.py``: leak-aware time-series splitters — ``WalkForwardSplit``, ``PurgedKFold`` —
  and ``BlockBootstrap`` for uncertainty on time-series metrics.

- ``targets.py``: forward-looking labels, masked at the PM holdout.
- ``walk_forward.py``: ``walk_forward_predict`` — fit on the past, predict the next block,
  purging the label horizon. Its output is a forecast panel (docs/contracts).
- ``evaluate.py``: ``qlike`` and ``forecast_skill`` — loss against a naive baseline.

Worked example: ``notebooks/60_ml/01_volatility_forecast_sizing.ipynb``.
"""
