"""E11 break-even map: the formulas, on small hand-built E7 result tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import break_even as be  # noqa: E402


def test_required_hit_matches_simulation():
    # every trade moves 2 cents; cost 1.6 cents -> need (2h - 1) * 2 = 1.6 -> h = 0.9
    t = pd.DataFrame({"mid_move": [0.02] * 9 + [-0.02], "spread_cost": [0.01] * 10})
    r = be.required_hit(t)
    assert r["hit_rate"] == pytest.approx(0.9)
    assert r["required_hit_rate"] == pytest.approx(0.9)
    assert r["possible"]
    # half the trades don't move: need (2h - 1) * 2 * 0.5 = 1.6 -> h = 1.3, impossible
    t2 = pd.DataFrame({"mid_move": [0.02, 0.0] * 5, "spread_cost": [0.01] * 10})
    r2 = be.required_hit(t2)
    assert r2["required_hit_rate"] == pytest.approx(1.3)
    assert not r2["possible"]


def test_next_move_bound_is_impossible():
    b = be.next_move_bound()
    assert (~b["possible"]).all()
    assert b.loc[b.spread_ticks == 1, "round_trip_cost_c"].item() == pytest.approx(1.6)
    assert b.loc[b.spread_ticks == 1, "required_hit_rate"].item() == pytest.approx(2.1)


def _e7a(tmp):
    d = tmp / "e7a"
    d.mkdir()
    rows = []
    for strat, model, move, spread in (("model", "linear", 0.002, 0.018), ("oracle", "oracle", 0.03, 0.02)):
        rows.append({"strategy": strat, "model": model, "horizon_ms": 100, "q": 0.01, "trades_per_day": 10,
                     "hit_rate": 0.6, "mid_move": move, "spread_cost": spread,
                     "net_per_share": move - spread - 2 * be.FEE})
    pd.DataFrame(rows).to_csv(d / "test_grid.csv", index=False)
    return d


def test_taker_grid(tmp_path):
    g = be.taker_grid(_e7a(tmp_path)).set_index("strategy")
    m = g.loc["model"]
    assert m.cost_c == pytest.approx(2.4)                         # 1.8 spread + 0.6 fees
    assert m.coverage == pytest.approx(0.2 / 2.4)
    assert m.breakeven_fee_side_c == pytest.approx((0.2 - 1.8) / 2)
    assert m.breakeven_spread_c == pytest.approx(0.2 - 0.6)
    assert m.share_of_oracle == pytest.approx(0.2 / 3.0)
    assert m.share_of_oracle_needed == pytest.approx(2.4 / 3.0)
    assert g.loc["oracle"].net_c == pytest.approx(3.0 - 2.6)


def test_taker_grid_rejects_inconsistent_costs(tmp_path):
    d = _e7a(tmp_path)
    g = pd.read_csv(d / "test_grid.csv")
    g["net_per_share"] += 0.001                                   # a different fee than assumed
    g.to_csv(d / "test_grid.csv", index=False)
    with pytest.raises(AssertionError):
        be.taker_grid(d)


def test_avoid_through():
    # queue fills: 40% of shares, -0.3c markout; trade-through fills: 60%, -0.6c
    mf = pd.DataFrame({"config": ["S0", "S0"], "fill_type": ["our turn in the queue", "price moved through us"],
                       "share_of_shares": [0.4, 0.6], "edge_c": [0.6, 0.0],
                       "markout_100ms_c": [-0.3, -0.6], "markout_1000ms_c": [-0.3, -0.6]})
    a = be.avoid_through(mf).set_index("rebate_c")
    lo, hi = a.loc[be.REBATE * 100], a.loc[be.REBATE_HIGH * 100]
    assert lo.net_queue_fills_only_c == pytest.approx(-0.1)      # queue fills alone still lose at 0.20c
    assert not lo.possible
    # at 0.32c: 0.4 * 0.02 + 0.6 (1 - x)(-0.28) = 0  ->  x = 1 - 0.008 / 0.168
    assert hi.possible
    assert hi.through_fills_to_avoid == pytest.approx(1 - 0.4 * 0.02 / (0.6 * 0.28))
    assert hi.net_all_fills_c == pytest.approx(0.4 * 0.02 + 0.6 * -0.28)


def test_maker_strategies_breakeven(tmp_path):
    d = tmp_path / "e7c"
    d.mkdir()
    shares, rebate = 1_000_000, be.REBATE
    net = -0.003 * shares                                          # -0.3c per share after a 0.2c rebate
    pd.DataFrame([{"variant": "base", "config": "S0", "shares_day": shares, "net_usd_day": net,
                   "rebates_usd_day": rebate * shares, "markout_1000ms_c": -0.5}]).to_csv(d / "test_grid.csv",
                                                                                          index=False)
    pd.DataFrame({"config": ["S0", "S0"], "rebate": [0.0, rebate],
                  "net_usd_day": [net - rebate * shares, net]}).to_csv(d / "rebates.csv", index=False)
    m = be.maker_strategies(d).iloc[0]
    assert m.breakeven_rebate_c == pytest.approx(0.5)
    assert m.net_at_high_rebate_usd_day == pytest.approx(net + (be.REBATE_HIGH - rebate) * shares)
    assert np.isclose(m.shortfall_at_high_rebate_c, 0.5 - be.REBATE_HIGH * 100)
