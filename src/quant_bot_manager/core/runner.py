"""Runner — turn a Bot into a planned / one-shot / continuous execution.

- ``make_plan``      : strategy targets -> priced order plan (no auth).
- ``print_plan``     : dry view.
- ``rebalance_once`` : connect-and-trade toward target once (gross-capped via ``risk.gross_ok``).
- ``run``            : the continuous process. Each cycle: mark-to-market -> store; consult the
                       kill-switch (``risk.evaluate`` over the stored equity path); rebalance only
                       when allowed and not yet done today; write a rich status blob for the UI.

All runtime state goes through ``core.store.Store`` (SQLite); live config and the kill-switch are
read from the store every cycle, so the UI can re-tune / pause / halt a running bot.
"""
from __future__ import annotations

import datetime as dt
import os
import time

from quant_bot_manager.core import notify, risk, state
from quant_bot_manager.core.schema import BotConfig
from quant_bot_manager.core.store import Store


def utcnow():
    return dt.datetime.now(dt.UTC)


ALERT_AFTER_ERRORS = 3   # consecutive cycle errors before ONE out-of-band alert (de-duped per streak)
MAX_SIGNAL_AGE_DAYS = 4  # a signal older than this (lagged/failed feed) is NOT traded (leak-safe != leak-fresh)
RF_ANNUAL = 0.04         # cost-of-cash hurdle rate for live monitoring (~ fred.TBILL_FALLBACK; reporting only)


def rf_hurdle(capital: float, elapsed_days: float, rf_annual: float = RF_ANNUAL) -> float:
    """Financing cost of the deployed capital over ``elapsed_days`` (AGENTS.md cost-of-cash) — the risk-free
    hurdle the strategy must clear, so 'is it making money' means 'beat cash', not 'beat zero'."""
    return capital * rf_annual * max(elapsed_days, 0.0) / 365.25


def _days_since(first_ts, now) -> float:
    """Days from an ISO timestamp string to ``now`` (tz-aware); 0 if missing/unparseable."""
    if not first_ts:
        return 0.0
    try:
        first = dt.datetime.fromisoformat(first_ts)
        if first.tzinfo is None:
            first = first.replace(tzinfo=dt.UTC)
        return max((now - first).total_seconds() / 86400.0, 0.0)
    except (TypeError, ValueError):
        return 0.0


def make_plan(bot, capital: float, method: str):
    """Priced plan for every leg the strategy covers — zero targets included, so they get closed."""
    tgt, asof, last_px = bot.strategy(method)
    legs = list(tgt.index)
    px = bot.broker.public_prices(legs)
    px = {lg: px.get(lg) or last_px.get(lg) for lg in legs}
    plan = bot.broker.build_plan(tgt, capital, px)
    gross = float(plan["notional_usdt"].abs().sum()) / capital if not plan.empty else 0.0
    return plan, asof, gross


def print_plan(bot, capital: float, method: str):
    plan, asof, gross = make_plan(bot, capital, method)
    print(f"[{bot.name}] targets asof {str(asof)[:10]} | gross {gross:.2f}x | capital ${capital:,.0f} | {method}")
    if gross == 0:
        print("  (all targets flat — a rebalance closes whatever is open)")
    else:
        for _, r in plan.iterrows():
            print(f"  {r.side:4s} {r.symbol:16s} ({r.venue:4s}) {r.qty:+.5f}  ~{r.notional_usdt:+,.0f} USDT @ {r.price:,.2f}")
    return plan, asof, gross


def baseline(bot, **flags) -> BotConfig:
    """The bot's YAML defaults overlaid with the flags actually given (None = not given)."""
    return (bot.default_config or BotConfig()).merge({k: v for k, v in flags.items() if v is not None})


def effective_config(base: dict, store: Store, mode: str) -> BotConfig:
    """What a bot trades with right now: ``base`` (YAML + CLI flags) overlaid with the store.

    Demo / testnet: the store wins, so the cockpit can re-tune a running bot. Live: what was typed at the
    shell is a ceiling. The store can still pause, halt, or tighten capital / max_gross / max_drawdown_pct,
    never loosen them, and it cannot switch the weighting method.
    """
    stored = store.read_config()
    if mode == "live":
        caps = {k: min(float(base[k]), float(stored[k])) for k in ("capital", "max_gross", "max_drawdown_pct")
                if k in stored}
        switches = {k: bool(base[k]) or bool(stored.get(k)) for k in ("paused", "halt")}
        stored = {**caps, **switches}
    return BotConfig.from_dict({**base, **stored})


def mark(bot, store: Store, capital: float) -> tuple[float, float, float]:
    """Mark the account to market and record it: the kill-switch only knows what is in the store."""
    eq, fe, se = bot.broker.mark_to_market()
    store.append_equity(utcnow().isoformat(), eq, fe, se)
    if store.get_faucet_offset() is None:             # set once: free demo-faucet cash above strategy capital
        store.set_faucet_offset(store.all_equity_totals()[0] - capital)
    store.rebase_capital(capital)
    return eq, fe, se


def check_risk(bot, cfg: BotConfig, store: Store) -> risk.RiskDecision:
    """Kill-switch decision on DE-FAUCETED equity (a faucet top-up can't hide a real drawdown); a fresh
    drawdown breach is latched and alerted here, whichever path found it."""
    decision = risk.evaluate(cfg, store.all_strategy_equity(), auto_halted=store.get_auto_halted())
    if decision.triggered_auto_halt:
        store.set_auto_halted(True)
        msg = (f"drawdown {decision.drawdown:.1%} breached -{cfg.max_drawdown_pct:.0%}; "
               "trading latched off until cleared.")
        notify.send("AUTO-HALT", f"{bot.name}: {msg}")
        print(f"[{bot.name}] {utcnow().isoformat()} *** AUTO-HALT *** {msg}", flush=True)
    return decision


def rebalance_once(bot, cfg: BotConfig, *, store: Store | None = None, from_flat: bool = False,
                   marked: bool = False):
    """Rebalance toward target once, honoring the kill-switch AND the gross cap on EVERY caller —
    the runner loop, ``cli rebalance``, and the cockpit's 'Rebalance now'. ``cfg`` is the baseline;
    halt / paused / latched auto-halt and any re-tuned knobs are read FRESH from ``store`` (see
    :func:`effective_config`), before planning and again right before the first order, so a HALT pressed
    while prices download is honored. A cross-process lock serializes the critical section so the loop and
    a manual rebalance can't double-trade. The account is marked to market first, so the drawdown check
    sees today's equity (``marked=True``: the caller just did). Returns (placed, asof, gross, status); status starts with

      ok       every order that was needed went through       -> day stamped
      NOOP     already at target, nothing to do               -> day stamped
      PARTIAL  some orders refused by the venue               -> the refused legs are retried next cycle
      FAILED   all orders refused                             -> retried next cycle
      STALE / SKIPPED   old signal / gross cap or capital too small for a leg's lot size -> retried next cycle
      BLOCKED  kill-switch, or the store belongs to another environment
      BUSY / DONE       another rebalance in flight / already rebalanced today

    Every attempt that got past the lock and the daily ledger leaves an audit row in the store; if one
    raises (feed or exchange down), the row says ERROR and the exception goes on to the caller.
    """
    store = store or Store(bot.name)
    mode = bot.broker.mode
    try:
        store.claim_mode(mode)
    except RuntimeError as e:
        return [], None, 0.0, f"BLOCKED({e})"

    if not marked:
        mark(bot, store, effective_config(cfg.to_dict(), store, mode).capital)

    def blocked() -> str | None:
        decision = check_risk(bot, effective_config(cfg.to_dict(), store, mode), store)
        return None if decision.can_trade else f"BLOCKED({'; '.join(decision.reasons) or 'halted'})"

    if why := blocked():                              # kill-switch covers the manual path too
        return [], None, 0.0, why
    # single-flight: serialize the read-gate -> place -> stamp critical section across processes, so the
    # runner loop and a manual rebalance can never double-trade the same account (a crashed holder's
    # stale lock is auto-stolen, so this can't deadlock the bot).
    owner = f"pid{os.getpid()}-{time.monotonic_ns()}"
    if not store.try_claim_rebalance_lock(owner, utcnow().isoformat()):
        return [], None, 0.0, "BUSY(another rebalance in flight)"
    logged = False
    try:
        today = utcnow().date().isoformat()
        if store.get_last_rebal_date() == today:      # already rebalanced today (by us or the other path)
            return [], None, 0.0, "DONE(already rebalanced today)"

        def finish(placed, asof, gross, status):
            nonlocal logged
            logged = True
            store.append_rebalance(utcnow().isoformat(), str(asof), gross, status, len(placed),
                                   ";".join(f"{v} {s} {sy} {a}" for v, s, sy, a in placed))
            return placed, asof, gross, status

        live = effective_config(cfg.to_dict(), store, mode)
        plan, asof, gross = make_plan(bot, live.capital, live.method)
        age = (utcnow().date() - asof.date()).days if asof is not None else None
        if age is None or age > MAX_SIGNAL_AGE_DAYS:   # stale/failed feed: skip + self-heal (don't stamp the day)
            return finish([], asof, gross, f"STALE(signal {age if age is not None else '?'}d old)")
        # planning took a while (feeds, prices): the cap and the switches may have changed since
        ok, why = risk.gross_ok(gross, effective_config(cfg.to_dict(), store, mode).max_gross)
        if not ok:
            return finish([], asof, gross, f"SKIPPED({why})")
        if small := bot.broker.untradable(plan, live.capital):
            return finish([], asof, gross, f"SKIPPED(capital {live.capital:,.0f} too small: {'; '.join(small)})")
        if why := blocked():
            return finish([], asof, gross, why)
        # After a partial rebalance only the refused legs are retried; the rest is done for today — unless
        # capital or method changed since: legs sized differently would not hedge each other.
        sizing = {"date": today, "capital": live.capital, "method": live.method}
        retry = store.get_kv("refused_legs") or {}
        if sizing.items() <= retry.items():
            plan = plan[plan["symbol"].isin(retry["symbols"])]
        placed, failed = bot.broker.rebalance_to_target(plan, from_flat=from_flat)
        if failed:
            legs = ", ".join(f"{s} {sy}: {reason}" for _, s, sy, reason in failed)
            status = f"{'PARTIAL' if placed else 'FAILED'}({len(failed)} refused: {legs})"
            store.set_kv("refused_legs", {**sizing, "symbols": [sy for _, _, sy, _ in failed]})
        else:
            status = "ok" if placed else "NOOP(already at target)"
        if not failed or from_flat:                   # from_flat ignores holdings: a retry could double up
            store.set_last_rebal_date(today)
        return finish(placed, asof, gross, status)
    except Exception as e:
        if not logged:
            store.append_rebalance(utcnow().isoformat(), "", 0.0, f"ERROR({type(e).__name__}: {str(e)[:120]})", 0, "")
        raise
    finally:
        store.release_rebalance_lock(owner)


def run(bot, *, max_cycles: int = 0, **flags):
    """The continuous process. ``flags`` are BotConfig fields given at the shell (``capital=``, ``method=``,
    ``max_gross=``, ``interval_min=``); None or absent means the bot's YAML default."""
    store = Store(bot.name)
    mode = bot.broker.mode
    pid, started = os.getpid(), utcnow().isoformat()
    try:
        base = baseline(bot, **flags).to_dict()
        bot.broker.connect()
    except Exception as e:                            # e.g. missing keys: show it, don't look "running"
        other = state.is_running(bot.name) and store.read_status().get("pid") != pid \
            and not store.read_status().get("starting")            # a healthy loop: leave its status alone
        if store.owner_mode() in (None, mode) and not other:
            store.write_status({**store.read_status(), "pid": None, "starting": False, "last_heartbeat": None,
                                "error": f"start failed — {type(e).__name__}: {str(e)[:160]}"})
        raise
    store.claim_mode(mode)
    print(f"[{bot.name}] START {started} pid={pid} mode={mode} {effective_config(base, store, mode)}", flush=True)

    cyc = 0
    err_streak = 0          # consecutive cycle errors; alert once when the streak crosses the threshold
    alerted = None          # de-dup rebalance alerts: one per episode of the same trouble
    while True:
        cyc += 1
        ts = utcnow()
        cfg = effective_config(base, store, mode)
        try:
            eq, fe, se = mark(bot, store, cfg.capital)
            decision = check_risk(bot, cfg, store)
            if decision.can_trade:
                today = ts.date().isoformat()
                if store.get_last_rebal_date() != today:
                    # rebalance_once stamps the shared daily ledger when the book is at target; anything
                    # else leaves it unset, so the next cycle retries. Known residual: the audit row is
                    # written AFTER the broker call, so a hard kill mid-placement loses it.
                    placed, asof, gross, status = rebalance_once(bot, cfg, store=store, marked=True)
                    print(f"[{bot.name}] {ts.isoformat()} REBALANCE [{status}] {len(placed)} orders "
                          f"(asof {str(asof)[:10]}, gross {gross:.2f}x)", flush=True)
                    kind = status.split("(")[0]
                    if kind not in ("STALE", "SKIPPED", "PARTIAL", "FAILED"):
                        alerted = None
                    elif kind != alerted:
                        notify.send(kind, f"{bot.name}: {status} — the book is not at target; retrying every cycle.")
                        alerted = kind
            elif decision.reasons:
                print(f"[{bot.name}] {ts.isoformat()} NO-TRADE: {'; '.join(decision.reasons)}", flush=True)

            strat_eq = eq - (store.get_faucet_offset() or 0.0)
            rf_cost = rf_hurdle(cfg.capital, _days_since(store.first_equity_ts(), ts))   # cost-of-cash hurdle
            store.write_status({
                "pid": pid, "mode": mode, "started_at": started, "last_heartbeat": ts.isoformat(),
                "last_rebal_date": store.get_last_rebal_date(), "config": cfg.to_dict(), "cycle": cyc,
                "equity": eq, "fut_equity": fe, "spot_equity": se,
                "strategy_equity": strat_eq, "faucet_offset": store.get_faucet_offset(),
                "rf_cost": rf_cost, "excess_equity": strat_eq - rf_cost,   # equity NET of the risk-free financing hurdle
                "positions": bot.broker.positions_snapshot(),
                "can_trade": decision.can_trade, "halted": decision.halted or store.get_auto_halted(),
                "auto_halted": store.get_auto_halted(), "drawdown": decision.drawdown,
                "risk_reasons": decision.reasons, "error": None})
            print(f"[{bot.name}] {ts.isoformat()} equity={eq:.2f} (fut {fe:.2f} + spot {se:.2f}) cyc={cyc}", flush=True)
            err_streak = 0                              # a clean cycle resets the error streak
        except Exception as e:  # noqa: BLE001 — one bad cycle must not kill the loop
            err_streak += 1
            print(f"[{bot.name}] {ts.isoformat()} cycle error #{err_streak}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            if err_streak == ALERT_AFTER_ERRORS:
                notify.send("ERROR", f"{bot.name}: {err_streak} consecutive cycle errors; "
                            f"latest {type(e).__name__}: {str(e)[:120]}")
            try:
                # keep the last good reading (equity, halted, ...) on screen next to the error
                store.write_status({**store.read_status(), "pid": pid, "mode": mode, "started_at": started,
                                    "starting": False, "last_heartbeat": ts.isoformat(), "config": cfg.to_dict(),
                                    "error": f"{type(e).__name__}: {str(e)[:160]}"})
            except Exception:  # noqa: BLE001
                pass
        if max_cycles and cyc >= max_cycles:
            print(f"[{bot.name}] reached max-cycles={max_cycles}, exiting.", flush=True)
            break
        time.sleep(cfg.interval_min * 60)
