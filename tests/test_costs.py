from alpha_lab.backtest.costs import CostScenario, cost_scenarios
from alpha_lab.utils.config import load_config


def test_cost_scenarios_from_config_block():
    costs = {
        "zero": {"fee_bps_per_side": 0, "slippage_bps_per_side": {"A": 0, "B": 0, "C": 9}},
        "stress": {"fee_bps_per_side": 5, "slippage_bps_per_side": {"A": 3, "B": 5, "C": 9},
                   "include_funding": True},
    }
    zero, stress = cost_scenarios(costs, ["A", "B"], names=("zero", "stress"))
    assert zero == CostScenario("zero", 0.0, {"A": 0.0, "B": 0.0}, False)  # funding defaults off
    assert stress == CostScenario("stress", 5.0, {"A": 3.0, "B": 5.0}, True)  # only asked symbols


def test_default_names_match_the_crypto_config():
    cfg = load_config("crypto_intraday")
    names = [s.name for s in cost_scenarios(cfg["costs"], ["BTCUSDT", "ETHUSDT"])]
    assert names == ["zero", "perp_base", "perp_stress"]
