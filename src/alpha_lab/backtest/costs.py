"""Named cost scenarios for the backtest engine.

A study should report every result under several cost assumptions side by side
(zero / base / stress) and hang its verdict on the harshest. Scenarios are declared
once in a config's ``costs`` block (see ``configs/crypto_intraday.yaml``) and read here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CostScenario:
    """One set of trading-cost assumptions, ready to pass to ``run_backtest``."""

    name: str
    fee_bps: float                 # one-way commission -> ``costs_bps``
    slip_bps: dict[str, float]     # one-way slippage per symbol -> ``slippage_bps``
    use_funding: bool              # whether to pass the funding panel


def cost_scenarios(
    costs: dict,
    symbols: Sequence[str],
    names: Sequence[str] = ("zero", "perp_base", "perp_stress"),
) -> list[CostScenario]:
    """Build the named scenarios from a config ``costs`` block, restricted to ``symbols``."""
    out = []
    for name in names:
        block = costs[name]
        out.append(CostScenario(
            name=name,
            fee_bps=float(block["fee_bps_per_side"]),
            slip_bps={s: float(block["slippage_bps_per_side"][s]) for s in symbols},
            use_funding=bool(block.get("include_funding", False)),
        ))
    return out
