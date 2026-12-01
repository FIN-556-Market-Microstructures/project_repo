#!/usr/bin/env python3
"""Side-by-side headline numbers for two or more stocks, from their results folders.

Each --stock is NAME=FOLDER, the folder holding e4/ e5/ e6/ e10/ e7a/ e7b/ e7c/
e11/ e12/ as written by the experiment scripts (or scripts/run_stock.py; for a
second stock, download its results with
`rclone copy box:fin556/<ticker>/results results/<ticker>`). Missing
experiments show as "—". Only aggregate results are read: no market data.

    python scripts/compare_stocks.py --stock NVDA=results --stock AMD=results/amd --out comparison.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REBATE_C = 0.20          # the rebate (cents per share) used in E7c / E12
FEE = 0.0030             # taker fee per share each way (E7a)


def _csv(folder: Path, rel: str):
    p = folder / rel
    return pd.read_csv(p) if p.exists() else None


def _pick(df, query: dict, col):
    if df is None:
        return np.nan
    m = np.ones(len(df), bool)
    for k, v in query.items():
        if k not in df:
            return np.nan
        m &= (df[k] == v).to_numpy()
    return df.loc[m, col].iloc[0] if m.any() and col in df else np.nan


def metrics(folder: Path) -> dict:
    """(section, metric) -> (value, format)."""
    out = {}
    d = _csv(folder, "e10/data.csv")
    out[("Market", "Share of book events at a 1-tick spread (April)")] = (_pick(d, {"split": "test"}, "share_1_tick"), "pct")
    out[("Market", "Median time to the next mid move (ms, April)")] = (_pick(d, {"split": "test"}, "median_next_dt_ms"), "f1")
    e4, e5 = _csv(folder, "e4/test.csv"), _csv(folder, "e5/test.csv")
    for h in (10, 100):
        out[("Prediction (100 ms clock)", f"Linear R² at {h} ms")] = (_pick(e4, {"features": "all", "horizon_ms": h}, "r2_oos"), "pct2")
        out[("Prediction (100 ms clock)", f"LightGBM R² at {h} ms")] = (_pick(e5, {"horizon_ms": h}, "r2_oos"), "pct2")
    out[("Prediction (100 ms clock)", "LightGBM hit rate at 10 ms")] = (_pick(e5, {"horizon_ms": 10}, "hit_rate"), "pct")
    e6 = _csv(folder, "e6/significance.csv")
    days = _pick(e6, {"horizon_ms": 10}, "days_b_better")
    n = _pick(e6, {"horizon_ms": 10}, "days")
    out[("Prediction (100 ms clock)", "Days LightGBM beats linear at 10 ms")] = (
        f"{days:.0f} / {n:.0f}" if np.isfinite(days) and np.isfinite(n) else np.nan, "str")
    e10 = _csv(folder, "e10/test.csv")
    out[("Direction at book events", "Accuracy, queue imbalance alone")] = (_pick(e10, {"model": "qi_logit"}, "accuracy"), "pct")
    out[("Direction at book events", "Accuracy, LightGBM")] = (_pick(e10, {"model": "gbm"}, "accuracy"), "pct")
    out[("Direction at book events", "Log-loss skill, LightGBM")] = (_pick(e10, {"model": "gbm"}, "log_loss_skill"), "pct")
    e7a = _csv(folder, "e7a/test_grid.csv")
    m = e7a[e7a.strategy == "model"] if e7a is not None else None
    cost = (m["spread_cost"] + 2 * FEE) if m is not None else None
    out[("Taking liquidity (E7a)", "Best coverage of costs by a model setting")] = (
        (m["mid_move"] / cost).max() if m is not None else np.nan, "pct")
    out[("Taking liquidity (E7a)", "Best break-even fee per side (¢)")] = (
        ((m["mid_move"] - m["spread_cost"]) / 2).max() * 100 if m is not None else np.nan, "c2")
    b = _csv(folder, "e7b/overall.csv")
    out[("Posting (E7b)", "Edge at fill (¢)")] = (_pick(b, {"group": "all"}, "edge_at_fill_c"), "c2")
    out[("Posting (E7b)", "Markout 100 ms (¢)")] = (_pick(b, {"group": "all"}, "markout_100ms_c"), "c2")
    out[("Posting (E7b)", "Fills by trade-through")] = (_pick(b, {"group": "all"}, "through_share_of_fills"), "pct")
    for exp, label in (("e7c", "Quoting, 100 ms decisions (E7c)"), ("e12", "Quoting, book-event decisions (E12)")):
        g = _csv(folder, f"{exp}/test_grid.csv")
        nps = _pick(g, {"variant": "base", "config": "S0"}, "net_per_share_c")
        out[(label, "No signal: net $/day")] = (_pick(g, {"variant": "base", "config": "S0"}, "net_usd_day"), "usd")
        out[(label, "No signal: net per share (¢)")] = (nps, "c2")
        out[(label, "No signal: break-even rebate (¢)")] = (REBATE_C - nps, "c2u")
    cmp = _csv(folder, "e12/compare.csv")
    ch = _csv(folder, "e12/chosen.csv")
    if cmp is not None and ch is not None and (ch.model == "gbm").any():
        c = ch.loc[ch.model == "gbm", "config"].iloc[0]
        r = cmp[(cmp.config == c) & (cmp.comparison == "S1e - S0 (equal volume)")]
        if len(r):
            out[("Quoting, book-event decisions (E12)", "LightGBM signal value, equal volume ($/day)")] = (
                f"{r.mean_usd_day.iloc[0]:+,.0f} (t {r.t_days.iloc[0]:.1f})", "str")
    g = _csv(folder, "e12/test_grid.csv")
    nps0 = _pick(g, {"variant": "exchange time", "config": "S0"}, "net_per_share_c")
    out[("Quoting, book-event decisions (E12)", "No delay at all: break-even rebate (¢)")] = (REBATE_C - nps0, "c2u")
    return out


def fmt(v, kind):
    if isinstance(v, str):
        return v
    if v is None or not np.isfinite(v):
        return "—"
    return {"pct": f"{v:.1%}", "pct2": f"{v:.2%}", "f1": f"{v:.1f}", "c2": f"{v:+.2f}¢", "c2u": f"{v:.2f}¢",
            "usd": f"{v:+,.0f}"}.get(kind, str(v))


def table(stocks: dict) -> str:
    ms = {name: metrics(Path(folder)) for name, folder in stocks.items()}
    keys = list(dict.fromkeys(k for m in ms.values() for k in m))
    lines = ["| Section | Metric | " + " | ".join(stocks) + " |", "|---|---|" + "---|" * len(stocks)]
    last = None
    for sec, metric in keys:
        cells = [fmt(*ms[n].get((sec, metric), (np.nan, ""))) for n in stocks]
        lines.append(f"| {sec if sec != last else ''} | {metric} | " + " | ".join(cells) + " |")
        last = sec
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stock", action="append", required=True, metavar="NAME=FOLDER")
    ap.add_argument("--out", help="also write the table to this markdown file")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    stocks = {}
    for s in args.stock:
        if "=" not in s:
            ap.error(f"--stock takes NAME=FOLDER, got {s!r}")
        name, folder = s.split("=", 1)
        if not Path(folder).is_dir():
            ap.error(f"no folder {folder}")
        stocks[name] = folder
    md = table(stocks)
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
