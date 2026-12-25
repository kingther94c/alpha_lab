"""ML for forecasting.

- ``cv.py``: leak-aware time-series splitters — ``WalkForwardSplit``, ``PurgedKFold`` —
  and ``BlockBootstrap`` for uncertainty on time-series metrics.

Not built yet (see docs/ROADMAP.md, step 3): label builders, a walk-forward
fit/predict helper, and forecast evaluation against naive baselines. The walk-forward
loop currently lives in ``notebooks/90_crypto_intraday/30_ml.ipynb`` and ``40_*.ipynb``.
"""
