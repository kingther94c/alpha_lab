"""The cockpit renders from the store alone, and its kill-switch shows at once (streamlit AppTest, no server)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from streamlit.testing.v1 import AppTest

from quant_bot_manager.core import config
from quant_bot_manager.core.store import Store

APP = Path(__file__).resolve().parents[1] / "src" / "quant_bot_manager" / "ui" / "app.py"


def _button(at, text):
    return next(b for b in at.button if text in b.label)


def test_halt_shows_without_waiting_for_the_bot(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    s = Store(config.DEFAULT_BOT)
    now = dt.datetime.now(dt.UTC).isoformat()
    for total in (110_000.0, 108_500.0):
        s.append_equity(now, total, total, 0.0)
    s.write_status({"pid": 1, "mode": "demo", "last_heartbeat": now, "equity": 108_500.0,
                    "faucet_offset": 100_000.0, "rf_cost": 100.0, "drawdown": -0.15, "halted": False,
                    "config": {**config.DEFAULT_CONFIG}})
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception and "RUNNING" in at.metric[0].value
    assert at.metric[2].delta.startswith("-16.00%")          # -1,500 - 100 cash cost, on 10k — not on 110k
    _button(at, "HALT").click().run()
    assert s.read_config()["halt"] is True
    assert "HALTED" in at.metric[0].value and _button(at, "Release manual halt")
