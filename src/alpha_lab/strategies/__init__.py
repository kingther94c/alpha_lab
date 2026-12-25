"""Research strategies: named target-weight functions built from the package's parts.

Each module turns data into a **target-weight panel** for
:func:`alpha_lab.backtest.vector.run_backtest`. The larger ones (``crypto_book``,
``congress_book``) also expose ``latest_target_weights`` — the research → execution
handoff that a ``quant_bot_manager`` strategy adapts to live data.

The engine itself lives in :mod:`alpha_lab.backtest`; nothing here is imported by it.
"""
