#!/usr/bin/env python3
"""E11: break-even map. What would it take for the E7 strategies to make money?

Reads the E7 results (no market data needed) and, for each strategy, solves
for the cost level at which it would break even:

Taking liquidity (E7a, cross the spread and exit after h ms)
    cost per share = round-trip spread paid + 2 x taker fee; gain = mid move captured
    - coverage: gain / cost (1.0 = break even)
    - break-even fee per side: (gain - spread) / 2; negative = loses even with free trading
    - break-even spread: the widest round-trip spread at which it would pay, at our fee
    - required hit rate: with the same move sizes, the share of moves called right
      needed to break even, against the share achieved (by spread at entry)

Posting quotes (E7b single orders, E7c quoting all day)
    - break-even rebate per share: the exchange rebate at which the strategy's
      trading P&L per share (spread earned minus adverse moves) would be zero
    - by queue size, spread, fill type and time to fill (E7b), and by strategy (E7c)

    python scripts/break_even.py --results results --out results/e11
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TICK = 0.01
FEE = 0.0030            # taker fee per share each way (E7a, and E7c's closing trades)
REBATE = 0.0020         # maker rebate per share used in E7c
REBATE_HIGH = 0.0032    # the highest rebate E7c tested


def cents(x):
    return x * 100


# --------------------------------------------------------------------------- taking liquidity

def taker_grid(e7a: Path) -> pd.DataFrame:
    g = pd.read_csv(e7a / "test_grid.csv")
    out = pd.DataFrame({
        "strategy": g["strategy"], "model": g["model"], "horizon_ms": g["horizon_ms"], "top": g["q"],
        "trades_per_day": g["trades_per_day"], "hit_rate": g["hit_rate"],
        "move_c": cents(g["mid_move"]), "spread_c": cents(g["spread_cost"]), "fees_c": cents(2 * FEE),
    })
    out["cost_c"] = out["spread_c"] + out["fees_c"]
    out["net_c"] = out["move_c"] - out["cost_c"]
    out["coverage"] = out["move_c"] / out["cost_c"]
    out["breakeven_fee_side_c"] = (out["move_c"] - out["spread_c"]) / 2
    out["breakeven_spread_c"] = out["move_c"] - out["fees_c"]
    orc = out[out.strategy == "oracle"].set_index(["horizon_ms", "top"])["move_c"]
    key = list(zip(out["horizon_ms"], out["top"]))
    out["oracle_move_c"] = [orc.get(k, np.nan) for k in key]
    out["share_of_oracle"] = out["move_c"] / out["oracle_move_c"]
    out["share_of_oracle_needed"] = out["cost_c"] / out["oracle_move_c"]
    # check against E7a's own net
    assert np.allclose(out["net_c"], cents(g["net_per_share"]), atol=1e-6), "E7a net doesn't match spread + fees"
    return out


def required_hit(t: pd.DataFrame) -> dict:
    """Hit rate needed to break even with these trades' move sizes and costs.

    Per trade: gain = dir * mid_move. On trades where the mid moved, with hit
    rate h and mean absolute move m, the mean gain is about (2h - 1) m times
    the share of trades that moved. Break even: (2h - 1) m p = cost."""
    moved = t["mid_move"] != 0
    p = float(moved.mean())
    m = float(t.loc[moved, "mid_move"].abs().mean()) if moved.any() else np.nan
    h = float((t.loc[moved, "mid_move"] > 0).mean()) if moved.any() else np.nan   # moves are in the trade's direction
    cost = float((t["spread_cost"] + 2 * FEE).mean())
    need = 0.5 * (1 + cost / (m * p)) if m and p else np.nan
    return {"trades": len(t), "share_moved": p, "mean_abs_move_c": cents(m), "hit_rate": h,
            "cost_c": cents(cost), "required_hit_rate": need,
            "possible": bool(need <= 1) if np.isfinite(need) else False}


def taker_by_spread(e7a: Path) -> pd.DataFrame:
    t = pd.read_parquet(e7a / "trades_chosen.parquet").copy()
    t["mid_move"] = t["dir"] * (t["mid_exit"] - t["mid_entry"])        # in the trade's direction
    entry_half = (t["entry_px"] - t["mid_entry"]).abs()
    t["entry_spread_ticks"] = np.where(np.round(2 * entry_half / TICK, 6) <= 1, "1 tick", "2+ ticks")
    rows = []
    for (model, h, q), g in t.groupby(["model", "horizon_ms", "q"]):
        for name, s in [("all", g)] + list(g.groupby("entry_spread_ticks")):
            r = required_hit(s)
            r.update({"model": model, "horizon_ms": h, "top": q, "entry_spread": name})
            rows.append(r)
    cols = ["model", "horizon_ms", "top", "entry_spread", "trades", "share_moved", "mean_abs_move_c", "hit_rate",
            "cost_c", "required_hit_rate", "possible"]
    return pd.DataFrame(rows)[cols]


def next_move_bound() -> pd.DataFrame:
    """Trading on the NEXT mid change alone (the E10 target): one change moves the
    mid by half a tick when one side of a 1-tick book moves. Even a perfect call
    gains 0.5 cent against a round-trip cost of the spread plus fees."""
    rows = []
    for k in (1, 2, 3):
        move = 0.5                      # cents: a one-tick change on one side moves the mid half a tick
        cost = k * 1.0 + cents(2 * FEE)
        rows.append({"spread_ticks": k, "gain_if_always_right_c": move, "round_trip_cost_c": cost,
                     "required_hit_rate": 0.5 * (1 + cost / move), "possible": cost <= move})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- posting quotes

def _group(df: pd.DataFrame, by: str, label: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=True):
        w = g["filled"].to_numpy(float)
        if w.sum() == 0:
            continue
        r = {"by": label, "group": key, "fills": int((w > 0).sum()), "shares": int(w.sum())}
        for c in ("edge_at_fill", "markout_100ms", "markout_1000ms", "markout_5000ms"):
            r[f"{c}_c"] = cents(np.average(g[c].fillna(0), weights=w))
        r["breakeven_rebate_c"] = -r["markout_1000ms_c"]
        rows.append(r)
    return pd.DataFrame(rows)


def maker_orders(e7b: Path) -> pd.DataFrame:
    o = pd.read_parquet(e7b / "orders.parquet")
    o = o[o["filled"] > 0].copy()
    o["all"] = "all"
    o["fill_type"] = np.where(o["through"], "price moved through us", "our turn in the queue")
    o["spread"] = np.where(o["spread_ticks"] <= 1, "1 tick", np.where(o["spread_ticks"] == 2, "2 ticks", "3+ ticks"))
    o["wait"] = pd.cut(o["time_to_fill_ms"], [-1, 10, 100, 1000, 10_000],
                       labels=["< 10 ms", "10-100 ms", "0.1-1 s", "1-10 s"]).astype(str)
    order = {"0": 0, "1-200": 1, "201-500": 2, "501-1k": 3, "1k-2k": 4, "2k-5k": 5, ">5k": 6}
    o["queue"] = o["queue_bucket"].astype(str)
    w = _group(o, "wait", "time to fill")
    w = w.iloc[np.argsort([["< 10 ms", "10-100 ms", "0.1-1 s", "1-10 s"].index(g) for g in w["group"]])]
    parts = [_group(o, "all", "all"), _group(o, "fill_type", "fill type"), _group(o, "spread", "spread"), w]
    q = _group(o, "queue", "queue ahead (shares)")
    q = q.iloc[np.argsort([order.get(str(g), 99) for g in q["group"]])]
    parts.insert(1, q)
    return pd.concat(parts, ignore_index=True)


def maker_strategies(e7c: Path) -> pd.DataFrame:
    g = pd.read_csv(e7c / "test_grid.csv")
    out = g[["variant", "config", "shares_day", "net_usd_day", "rebates_usd_day", "markout_1000ms_c"]].copy()
    out["net_c"] = cents(g["net_usd_day"] / g["shares_day"])
    out["rebate_c"] = cents(g["rebates_usd_day"] / g["shares_day"])
    out["before_rebate_c"] = out["net_c"] - out["rebate_c"]
    out["breakeven_rebate_c"] = -out["before_rebate_c"]
    out["net_at_high_rebate_usd_day"] = g["net_usd_day"] + (REBATE_HIGH - REBATE) * g["shares_day"]
    out["shortfall_at_high_rebate_c"] = out["breakeven_rebate_c"] - cents(REBATE_HIGH)
    reb = pd.read_csv(e7c / "rebates.csv")
    for cfg, r in reb.groupby("config"):         # consistency with E7c's own rebate table
        x = out[(out.variant == "base") & (out.config == cfg)]
        if len(x):
            slope = np.polyfit(r["rebate"], r["net_usd_day"], 1)[0]
            assert abs(slope - x["shares_day"].iloc[0]) / slope < 1e-6
    return out


def maker_by_fill(e7c: Path) -> pd.DataFrame:
    f = pd.read_parquet(e7c / "fills_chosen.parquet",
                        columns=["config", "qty", "through", "edge", "markout_100ms", "markout_1000ms"])
    rows = []
    for (cfg, thru), g in f.groupby(["config", "through"]):
        w = g["qty"].to_numpy(float)
        rows.append({"config": cfg, "fill_type": "price moved through us" if thru else "our turn in the queue",
                     "share_of_shares": w.sum() / f.loc[f.config == cfg, "qty"].sum(),
                     "edge_c": cents(np.average(g["edge"], weights=w)),
                     "markout_100ms_c": cents(np.average(g["markout_100ms"], weights=w)),
                     "markout_1000ms_c": cents(np.average(g["markout_1000ms"].fillna(0), weights=w))})
    out = pd.DataFrame(rows)
    out["breakeven_rebate_c"] = -out["markout_1000ms_c"]
    return out


def avoid_through(mf: pd.DataFrame) -> pd.DataFrame:
    """Upper bound for a signal that steers quotes: suppose it could skip EVERY fill
    where the price then moves through us, at no other cost. Per share (1 s
    markouts, as an approximation of trading P&L), with the queue fills left:
    net = markout of queue fills + rebate. Also the share of trade-through fills
    that would have to be avoided at each rebate (if possible at all)."""
    rows = []
    for cfg, g in mf.groupby("config"):
        q = g[g.fill_type == "our turn in the queue"].iloc[0]
        t = g[g.fill_type == "price moved through us"].iloc[0]
        for r in (REBATE, REBATE_HIGH):
            rc = cents(r)
            # remaining shares: wq + wt (1 - x); P&L: wq mq + wt (1 - x) mt + rebate on all
            # break even: wq (mq + rc) + wt (1 - x) (mt + rc) = 0
            a, b = q.share_of_shares * (q.markout_1000ms_c + rc), t.share_of_shares * (t.markout_1000ms_c + rc)
            x = 1 + a / b if b < 0 else 0.0
            rows.append({"config": cfg, "rebate_c": rc,
                         "net_all_fills_c": (a + b) / (q.share_of_shares + t.share_of_shares),
                         "net_queue_fills_only_c": q.markout_1000ms_c + rc,
                         "through_fills_to_avoid": x if 0 <= x <= 1 else np.nan,
                         "possible": bool(0 <= x <= 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- report

def md(df: pd.DataFrame, fmt: dict) -> str:
    lines = ["| " + " | ".join(fmt) + " |", "|" + "---|" * len(fmt)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r) for f in fmt.values()) + " |")
    return "\n".join(lines)


def summary(tg, tb, nb, mo, ms, mf, av) -> str:
    c2 = lambda x: f"{x:+.2f}¢"
    m = tg[tg.strategy == "model"]
    s = ["# E11: Break-even map", "",
         f"Costs as in E7: taker fee ${FEE:.4f}/share each way, maker rebate ${REBATE:.4f}/share "
         f"(highest tested ${REBATE_HIGH:.4f}). All numbers per share, April test days.", "",
         "## Taking liquidity (E7a)", "",
         f"Model settings: the move captured covers {m.coverage.min():.0%}–{m.coverage.max():.0%} of the cost. "
         f"Break-even fee per side ranges {m.breakeven_fee_side_c.min():+.2f}¢ to {m.breakeven_fee_side_c.max():+.2f}¢ "
         f"(negative on {int((m.breakeven_fee_side_c < 0).sum())} of {len(m)} settings: they lose even with free "
         f"trading). The widest spread at which any would pay: {m.breakeven_spread_c.max():+.2f}¢ round trip, "
         "against the 1¢ minimum round trip at a 1-tick spread.", ""]
    best = tg.sort_values(["strategy", "horizon_ms", "top"])
    s.append(md(best, {
        "Strategy": lambda r: r.strategy if r.strategy != "model" else r.model,
        "Horizon": lambda r: f"{r.horizon_ms:g} ms", "Top": lambda r: f"{r.top:.1%}",
        "Move": lambda r: c2(r.move_c), "Spread": lambda r: f"{r.spread_c:.2f}¢", "Cost": lambda r: f"{r.cost_c:.2f}¢",
        "Coverage": lambda r: f"{r.coverage:.0%}",
        "Of oracle's move: got / needed": lambda r: f"{r.share_of_oracle:.0%} / {r.share_of_oracle_needed:.0%}",
        "Break-even fee/side": lambda r: c2(r.breakeven_fee_side_c),
        "Break-even spread": lambda r: c2(r.breakeven_spread_c)}))
    s += ["", "**Hit rate needed with the same move sizes** (chosen settings, by spread at entry)", ""]
    s.append(md(tb, {
        "Model": lambda r: r.model, "Setting": lambda r: f"{r.horizon_ms:g} ms, top {r.top:.1%}",
        "Spread at entry": lambda r: r.entry_spread, "Trades": lambda r: f"{r.trades:,}",
        "Mean move": lambda r: f"{r.mean_abs_move_c:.2f}¢", "Cost": lambda r: f"{r.cost_c:.2f}¢",
        "Hit rate": lambda r: f"{r.hit_rate:.1%}", "Needed": lambda r: f"{r.required_hit_rate:.1%}"
        if r.possible else f"{r.required_hit_rate:.0%} (impossible)"}))
    s += ["", "**Trading on the next mid change alone** (the E10 target)", ""]
    s.append(md(nb, {"Spread": lambda r: f"{r.spread_ticks} tick{'s' if r.spread_ticks > 1 else ''}",
                     "Gain if always right": lambda r: f"{r.gain_if_always_right_c:.1f}¢",
                     "Round-trip cost": lambda r: f"{r.round_trip_cost_c:.1f}¢",
                     "Hit rate needed": lambda r: f"{r.required_hit_rate:.0%} (impossible)"}))
    s += ["", "## Posting quotes", "", "**Single posted orders (E7b)**: break-even rebate = minus the 1 s markout", ""]
    s.append(md(mo, {"By": lambda r: r.by, "Group": lambda r: str(r.group), "Fills": lambda r: f"{r.fills:,}",
                     "Edge": lambda r: c2(r.edge_at_fill_c), "Markout 100 ms": lambda r: c2(r.markout_100ms_c),
                     "Markout 1 s": lambda r: c2(r.markout_1000ms_c),
                     "Break-even rebate": lambda r: f"{r.breakeven_rebate_c:.2f}¢"}))
    base = ms[ms.variant == "base"]
    s += ["", "**Quoting all day (E7c)**: rebate needed for zero net", ""]
    s.append(md(base, {"Strategy": lambda r: r.config, "Shares/day": lambda r: f"{r.shares_day / 1e6:.2f}M",
                       "Net now": lambda r: c2(r.net_c), "Before rebate": lambda r: c2(r.before_rebate_c),
                       "Break-even rebate": lambda r: f"{r.breakeven_rebate_c:.2f}¢",
                       f"Net/day at {cents(REBATE_HIGH):.2f}¢": lambda r: f"${r.net_at_high_rebate_usd_day:,.0f}"}))
    s += ["", "**By fill type (E7c chosen strategies)**", ""]
    s.append(md(mf, {"Strategy": lambda r: r.config, "Fill type": lambda r: r.fill_type,
                     "Share of shares": lambda r: f"{r.share_of_shares:.0%}", "Edge": lambda r: c2(r.edge_c),
                     "Markout 1 s": lambda r: c2(r.markout_1000ms_c),
                     "Break-even rebate": lambda r: f"{r.breakeven_rebate_c:.2f}¢"}))
    return "\n".join(s) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "results" / "e11"))
    args = ap.parse_args(argv)
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tg = taker_grid(res / "e7a")
    tb = taker_by_spread(res / "e7a")
    nb = next_move_bound()
    mo = maker_orders(res / "e7b")
    ms = maker_strategies(res / "e7c")
    mf = maker_by_fill(res / "e7c")
    av = avoid_through(mf)
    for name, df in (("avoid_through", av), ("taker_grid", tg), ("taker_required_hit", tb), ("next_move_bound", nb),
                     ("maker_orders", mo), ("maker_strategies", ms), ("maker_by_fill", mf)):
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "summary.md").write_text(summary(tg, tb, nb, mo, ms, mf, av), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
