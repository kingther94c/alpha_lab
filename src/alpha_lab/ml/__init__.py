"""ML for forecasting.

- ``cv.py``: leak-aware time-series splitters — ``WalkForwardSplit``, ``PurgedKFold`` —
  and ``BlockBootstrap`` for uncertainty on time-series metrics.

- ``targets.py``: forward-looking labels (return, its cross-sectional rank, realized
  variance, max drawdown), masked at the PM holdout.
- ``walk_forward.py``: ``walk_forward_predict`` — fit on the past, predict the next block,
  purging the label horizon. Its output is a forecast panel (docs/contracts).
- ``evaluate.py``: ``qlike``, ``brier`` and ``forecast_skill`` (loss against a naive
  baseline), ``forecast_edge`` (the same for scores such as rank IC).
- ``models.py``: ``LogTarget`` — fit on log y, predict y without the bias.

Worked examples in ``notebooks/60_ml/``: ``01_volatility_forecast_sizing`` (a quantity),
``02_etf_rank_forecast`` (a ranking), ``03_crypto_vol_sizing`` (a forecast swapped into
a live sleeve), ``04_stress_regime_switch`` (a probability).
"""
