"""P7-04: a detached bot's stdout/stderr go to the bot's run.log (not DEVNULL), so a
crash-on-launch leaves a trace. Asserts the Popen wiring without spawning a real process."""
from __future__ import annotations

import subprocess

import pytest

from quant_bot_manager.core import config, state
from quant_bot_manager.core.store import Store


def _patch_paths(monkeypatch, tmp_path):
    def fake_paths(bot):
        d = tmp_path / bot
        d.mkdir(parents=True, exist_ok=True)
        return {"dir": d, "db": d / "bot.db", "log": d / "run.log",
                "equity": d / "e.csv", "rebalance": d / "r.csv",
                "state": d / "s.json", "config": d / "c.json", "status": d / "st.json"}

    monkeypatch.setattr(config, "paths", fake_paths)


def test_start_bot_logs_to_run_log_not_devnull(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, tmp_path)
    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"], captured["kwargs"] = cmd, kwargs
        return type("_P", (), {"pid": 4242})()

    monkeypatch.setattr(state.subprocess, "Popen", fake_popen)
    msg = state.start_bot(
        {"capital": 10000.0, "method": "equal_capital", "max_gross": 2.0, "interval_min": 15.0},
        "t_log")

    assert msg == "start requested"
    kw = captured["kwargs"]
    assert kw["stdout"] is not subprocess.DEVNULL and hasattr(kw["stdout"], "write")  # a real file, not /dev/null
    assert kw["stderr"] == subprocess.STDOUT                                          # stderr folds into the log
    log_path = tmp_path / "t_log" / "run.log"
    assert log_path.exists()                                                          # opened for append
    kw["stdout"].write(b"crash trace\n")                                              # the child can write through it
    kw["stdout"].flush()
    assert b"crash trace" in log_path.read_bytes()


def test_start_bot_refuses_when_already_running(tmp_path, monkeypatch):
    # P7-16 single-flight: a second Start must not spawn a second loop on the same bot/account
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(state, "is_running", lambda bot=None: True)
    spawned = {"popen": False}
    monkeypatch.setattr(state.subprocess, "Popen", lambda *a, **k: spawned.__setitem__("popen", True))
    msg = state.start_bot({"capital": 10000.0, "method": "equal_capital",
                           "max_gross": 2.0, "interval_min": 15.0}, "t_dup")
    assert "already running" in msg
    assert spawned["popen"] is False


CFG = {"capital": 10000.0, "method": "equal_capital", "max_gross": 2.0, "interval_min": 15.0}


def test_start_claims_the_bot_and_stop_releases_it(tmp_path, monkeypatch):
    """Two quick Starts spawn one process, Stop knows its pid, and a Start right after Stop works."""
    _patch_paths(monkeypatch, tmp_path)
    spawned, killed = [], []
    monkeypatch.setattr(state.subprocess, "Popen",
                        lambda cmd, **k: spawned.append(cmd) or type("_P", (), {"pid": 4242})())
    monkeypatch.setattr(state.subprocess, "run", lambda cmd, **k: killed.append(int(cmd[2])))     # Windows path
    monkeypatch.setattr(state.os, "kill", lambda pid, sig: killed.append(pid))
    assert state.start_bot(CFG, "t_claim") == "start requested"
    assert "already running" in state.start_bot(CFG, "t_claim") and len(spawned) == 1
    assert "stopped" in state.stop_bot("t_claim") and killed == [4242]
    assert not state.is_running("t_claim")
    assert state.start_bot(CFG, "t_claim") == "start requested" and len(spawned) == 2


def test_stop_leaves_a_pid_without_recent_heartbeat_alone(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(state.os, "kill", lambda *a: (_ for _ in ()).throw(AssertionError("killed a stranger")))
    state.Store("t_old").write_status({"pid": 1, "last_heartbeat": "2020-01-01T00:00:00+00:00"})
    assert "no recent heartbeat" in state.stop_bot("t_old")


def test_start_never_touches_a_live_bots_state(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(state.subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    s = Store("t_live")
    s.claim_mode("live")
    s.append_equity("2026-01-01T00:00:00+00:00", 500.0, 0.0, 0.0)
    s.write_config({"paused": True})
    assert "live" in state.start_bot(CFG, "t_live")
    assert s.read_config()["paused"] is True and s.read_status() == {}
