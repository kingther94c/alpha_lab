"""Backtest engine — framework-agnostic, vectorized pandas/numpy.

- ``vector.py``: ``run_backtest`` — target weights + prices -> ``BacktestResult``. Lags weights
  one bar; nets commission, slippage, perp funding and (with ``cash_rate``) the cost of cash.
- ``costs.py``: named cost scenarios (zero / base / stress) read from a config block.
- ``metrics.py``: ``summary`` (CAGR, vol, Sharpe, Sortino, max DD, Calmar, hit rate) and
  ``monthly_table``.
- ``bt_engine.py``: optional Backtrader cross-check of the vector engine.

Strategies live in :mod:`alpha_lab.strategies`; this package does not import them.
"""
